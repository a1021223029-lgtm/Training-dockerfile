import sglang.srt.model_executor.model_runner_components.weight_updater as w
import sglang.srt.server_args as s
src = open(s.__file__).read()
print("IMPORT_OK WeightUpdater:", hasattr(w, "WeightUpdater"), "_memtrace:", hasattr(w, "_memtrace"), "mori refs:", src.count("start_seed_via_mori"))
