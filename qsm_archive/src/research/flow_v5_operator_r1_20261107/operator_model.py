"""Full-volume endpoint CFM with a differentiable measurement update."""
from torch import nn
from v2_model import EndpointFlow


class OperatorEndpoint(nn.Module):
    def __init__(self, iterations=3, anchor=.1):
        super().__init__()
        self.backbone = EndpointFlow()
        self.iterations = iterations
        self.anchor = anchor
        self.measurement = None

    def bind(self, measurement):
        self.measurement = measurement

    def encode_condition(self, condition, geometry):
        assert self.measurement is not None, 'Bind the current input operator first'
        return self.backbone.encode_condition(condition, geometry), self.measurement

    def forward(self, state, condition, time, geometry, cached=None):
        cached, measurement = self.encode_condition(condition, geometry) if cached is None else cached
        endpoint = self.backbone(state, condition, time, geometry, cached)
        return measurement.correct(endpoint, self.iterations, self.anchor)
