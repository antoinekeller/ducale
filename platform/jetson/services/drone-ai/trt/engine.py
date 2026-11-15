"""A TensorRT engine driven with torch tensors (no pycuda): load a plan, one execution context per optimisation
profile, bind torch buffers by address, run on torch's current CUDA stream."""
import torch
import tensorrt as trt

LOGGER = trt.Logger(trt.Logger.WARNING)
TORCH_DTYPE = {
    trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.BF16: torch.bfloat16,
    trt.DataType.INT32: torch.int32, trt.DataType.INT64: torch.int64, trt.DataType.BOOL: torch.bool,
    trt.DataType.INT8: torch.int8, trt.DataType.UINT8: torch.uint8,
}


class Engine:
    def __init__(self, plan_path):
        self.runtime = trt.Runtime(LOGGER)
        with open(plan_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"cannot load {plan_path}")
        e = self.engine
        self.inputs = [e.get_tensor_name(i) for i in range(e.num_io_tensors)
                       if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.INPUT]
        self.outputs = [e.get_tensor_name(i) for i in range(e.num_io_tensors)
                        if e.get_tensor_mode(e.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT]
        self.contexts = {}

    def context(self, profile=0):
        if profile not in self.contexts:
            ctx = self.engine.create_execution_context()
            if self.engine.num_optimization_profiles > 1 or profile:
                ctx.set_optimization_profile_async(profile, torch.cuda.current_stream().cuda_stream)
            self.contexts[profile] = ctx
        return self.contexts[profile]

    def dtype(self, name):
        return TORCH_DTYPE[self.engine.get_tensor_dtype(name)]

    def run(self, feeds, profile=0, outputs=None):
        """feeds: {input name: contiguous cuda tensor of the engine's dtype}. -> {output name: tensor}.
        `outputs` may hand in preallocated buffers (their shape must match)."""
        ctx = self.context(profile)
        for name in self.inputs:
            t = feeds[name]
            if t.dtype != self.dtype(name):
                raise TypeError(f"{name}: got {t.dtype}, engine wants {self.dtype(name)}")
            ctx.set_input_shape(name, tuple(t.shape))
            ctx.set_tensor_address(name, t.data_ptr())
        out = {}
        for name in self.outputs:
            shape = tuple(ctx.get_tensor_shape(name))
            buf = (outputs or {}).get(name)
            if buf is None or tuple(buf.shape) != shape:
                buf = torch.empty(shape, dtype=self.dtype(name), device="cuda")
            ctx.set_tensor_address(name, buf.data_ptr())
            out[name] = buf
        if not ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        return out
