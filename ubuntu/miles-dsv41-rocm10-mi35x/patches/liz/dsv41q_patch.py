# install the dsv41 quantizer into Miles inside a container (idempotent)
import shutil
R = "/root/miles/miles/backends/megatron_utils"
shutil.copy("/shared_nfs/USER/dsv41/tools/quantizer_dsv41.py", R + "/megatron_to_hf/processors/quantizer_dsv41.py")
p = R + "/megatron_to_hf/processors/__init__.py"
s = open(p).read()
if "quantize_params_dsv41" not in s:
    s = s.replace("def quantize_params(args, megatron_name, converted_named_params, quantization_config, packed_weight_basenames=None):\n    if quantization_config is None:\n        return converted_named_params\n",
                  "def quantize_params(args, megatron_name, converted_named_params, quantization_config, packed_weight_basenames=None):\n    if quantization_config is None:\n        return converted_named_params\n    elif quantization_config.get(\"quant_method\") == \"dsv41\":\n        from .quantizer_dsv41 import quantize_params_dsv41\n\n        return quantize_params_dsv41(args, megatron_name, converted_named_params, quantization_config)\n", 1)
    open(p, "w").write(s)
a = R + "/actor.py"
t = open(a).read()
OLD = "        quantization_config = getattr(\n            self.hf_config, \"quantization_config\", None\n        )  # config-access-exempt: model-family schemas differ in optional quantization_config metadata\n"
if "MILES_DSV41_QUANT" not in t and OLD in t:
    t = t.replace(OLD, OLD + "        if quantization_config is None and __import__(\"os\").environ.get(\"MILES_DSV41_QUANT\") == \"1\":\n            quantization_config = {\"quant_method\": \"dsv41\"}\n", 1)
    open(a, "w").write(t)
print("dsv41q patch:", "quantize_params_dsv41" in open(p).read(), "MILES_DSV41_QUANT" in open(a).read())
