from mmaction.registry import MODELS
from .base import BaseRecognizer

@MODELS.register_module()
class SlowFastRL(BaseRecognizer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print("SlowFastRL model initialized")
        
    def extract_feat(self, inputs):
        print(f"Extract features, input type: {type(inputs)}")
        return super().extract_feat(inputs)
    
    def forward(self, inputs, data_samples=None, mode='tensor'):
        print(f"SlowFastRL forward, mode: {mode}")
        return super().forward(inputs, data_samples, mode)
