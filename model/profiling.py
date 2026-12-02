"""Optional inference breakdown kept out of the regular timing path."""

from contextlib import ExitStack, contextmanager
from time import perf_counter


class StageTimings:
    def __init__(self, torch, device):
        self.torch = torch
        self.device = device
        self.records = {
            stage: [] for stage in ("base_encoder", "age_encoder", "decoder", "rendering")
        }

    def _stamp(self):
        if self.device.type == "cuda":
            event = self.torch.cuda.Event(enable_timing=True)
            event.record(self.torch.cuda.current_stream(self.device))
            return event
        return perf_counter()

    @contextmanager
    def measure(self, stage):
        start = self._stamp()
        yield
        self.records[stage].append((start, self._stamp()))

    def _add_hooks(self, module, stage, stack):
        starts = []

        def before(_module, _inputs):
            starts.append(self._stamp())

        def after(_module, _inputs, _output):
            self.records[stage].append((starts.pop(), self._stamp()))

        stack.callback(module.register_forward_pre_hook(before).remove)
        stack.callback(module.register_forward_hook(after).remove)

    @contextmanager
    def network(self, net):
        with ExitStack() as stack:
            base = getattr(net, "pretrained_encoder", None)
            if base is not None:
                self._add_hooks(base, "base_encoder", stack)
            self._add_hooks(net.encoder, "age_encoder", stack)
            self._add_hooks(net.decoder, "decoder", stack)
            yield

    def seconds(self):
        if self.device.type == "cuda":
            # Read event timestamps after all device work, without serializing each stage.
            self.torch.cuda.synchronize(self.device)
            return {
                f"{stage}_seconds": sum(start.elapsed_time(end) for start, end in samples) / 1000
                for stage, samples in self.records.items()
            }
        return {
            f"{stage}_seconds": sum(end - start for start, end in samples)
            for stage, samples in self.records.items()
        }
