
class TargetedExpertGather:
    """Like ExpertGather, but each unit (one expert's converted tensors) goes only to the group rank that sends it to the
    rollout engine rank holding that expert (p2p): one all_to_all with uneven splits instead of an all-gather to everyone.

    Receiving ranks get only the units they send; p2p senders already ignore units their rollout loaders skip.
    """

    def __init__(self, *, group, replica_rank, replica_size, engine_gpu_counts, num_experts, engine_ep_size):
        import re

        self._group = group
        self._source_ranks = tuple(dist.get_process_group_ranks(group))
        self._me = self._source_ranks.index(dist.get_rank())
        self._replica_rank = replica_rank
        self._replica_size = replica_size
        self._engine_gpu_counts = tuple(engine_gpu_counts)
        self._experts_per_engine_rank = num_experts // engine_ep_size
        self._expert_id = re.compile(r"\.experts\.(\d+)\.")
        self._dest_by_engine_rank = None
        self._layouts = None
        self._send_sizes = ()
        self._recv_sizes = ()
        self._fallback = ExpertGather(group=group)

    def _init_destinations(self):
        from miles.backends.training_utils.weight_update.protocols.utils.rollout_engine_rank_assignment import (
            assign_rollout_engine_ranks_for_data_replica,
        )

        replicas = [None] * len(self._source_ranks)
        dist.all_gather_object(replicas, self._replica_rank, group=self._group)
        index_by_replica = {replica: index for index, replica in enumerate(replicas)}
        dest = {}
        for replica in range(self._replica_size):
            for assignment in assign_rollout_engine_ranks_for_data_replica(
                replica, self._replica_size, self._engine_gpu_counts
            ):
                if replica not in index_by_replica:
                    return False
                dest[assignment.rollout_engine_rank] = index_by_replica[replica]
        self._dest_by_engine_rank = dest
        return True

    def _dest_index(self, unit):
        match = self._expert_id.search(unit[0][0])
        assert match is not None, f"targeted expert gather got a unit without an expert id: {unit[0][0]}"
        return self._dest_by_engine_rank[int(match.group(1)) // self._experts_per_engine_rank]

    def __call__(self, units, *, device):
        group_size = len(self._source_ranks)
        if group_size == 1:
            return units
        if self._dest_by_engine_rank is None:
            if not self._init_destinations():
                self._dest_by_engine_rank = {}
        if not self._dest_by_engine_rank:
            return self._fallback(units, device=device)
        per_dest = [[] for _ in range(group_size)]
        for unit in units:
            per_dest[self._dest_index(unit)].append(unit)
        if self._layouts is None:
            mine = [_build_payload_layout(dest_units) for dest_units in per_dest]
            layouts = [None] * group_size
            dist.all_gather_object(layouts, mine, group=self._group)
            self._layouts = layouts
            alignment = max(layout.alignment for row in layouts for layout in row)

            def padded(nbytes):
                return (nbytes + alignment - 1) // alignment * alignment

            self._send_sizes = [padded(layouts[self._me][dest].nbytes) for dest in range(group_size)]
            self._recv_sizes = [padded(layouts[source][self._me].nbytes) for source in range(group_size)]
        send = torch.empty(sum(self._send_sizes), dtype=torch.uint8, device=device)
        send_payloads = list(send.split(self._send_sizes))
        for dest in range(group_size):
            _pack_units(per_dest[dest], self._layouts[self._me][dest], send_payloads[dest])
        recv = torch.empty(sum(self._recv_sizes), dtype=torch.uint8, device=device)
        recv_payloads = list(recv.split(self._recv_sizes))
        handle = None
        if sum(self._send_sizes) or sum(self._recv_sizes):
            handle = dist.all_to_all_single(
                recv,
                send,
                output_split_sizes=self._recv_sizes,
                input_split_sizes=self._send_sizes,
                group=self._group,
                async_op=True,
            )
        gathered = [
            unit
            for source in range(group_size)
            for unit in _unpack_units(self._layouts[source][self._me], recv_payloads[source])
        ]
        if handle is not None:
            handle.wait()
        return gathered
