from mmaction.registry import TRANSFORMS

@TRANSFORMS.register_module()
class DebugPrint:
    def __init__(self, key='video_name', prefix=''):
        self.key = key
        self.prefix = prefix

    def __call__(self, results):
        if self.key in results:
            print(f'{self.prefix}{results[self.key]}')
        else:
            print(f'{self.prefix}{self.key} not found')
        return results
