### See [Documentation](https://rapidai.github.io/RapidOCRDocs)

### ONNX Runtime CPU usage

ONNX Runtime workers can spend CPU time waiting for more work. To let idle
intra-op workers sleep, set the following option when creating the OCR engine.

```python
from rapidocr import RapidOCR

engine = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_allow_spinning": False})
```

Omit the option or use `None` (YAML `null`) to keep the runtime default.
Use `True` to explicitly allow [thread spinning](https://onnxruntime.ai/docs/performance/tune-performance/threading.html#thread-spinning-behavior).
Disabling spinning can reduce CPU use but may increase latency for some workloads.

Independently, `EngineConfig.onnxruntime.enable_cpu_mem_arena` allows reuse of
allocated memory. Its default is `False`. Enabling it may improve throughput
at the cost of a larger memory footprint. Measure each option separately.
