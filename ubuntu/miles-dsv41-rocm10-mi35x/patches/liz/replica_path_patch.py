# p2p replica must be built from the ENGINE's model dir (quantized layout), not the trainer's hf_checkpoint
p = "/root/miles/miles/backends/training_utils/weight_update/protocols/p2p.py"
s = open(p).read()
OLD = "model_path=self.args.hf_checkpoint,"
NEW = 'model_path=__import__("os").environ.get("MILES_P2P_REPLICA_MODEL_PATH") or self.args.hf_checkpoint,'
if "MILES_P2P_REPLICA_MODEL_PATH" not in s:
    assert OLD in s, "call site not found"
    s = s.replace(OLD, NEW, 1)
    open(p, "w").write(s)
print("replica path patch:", "MILES_P2P_REPLICA_MODEL_PATH" in open(p).read())
