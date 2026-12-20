"""Only the training batch and the student's current weights enter this feedback."""
import torch
class Feedback:
    def __init__(self,mode):
        self.mode=mode
        self.slow=None
    def __call__(self,c):
        if self.slow is None:self.slow=c.clone()
        rise=((c-self.slow)/.10).clamp(0,1)
        high=((c-.16)/.20).clamp(0,1)
        self.slow.lerp_(c,.08)
        strength=rise if 'rise' in self.mode else high
        if self.mode.startswith('up'):return .25+.75*strength
        return 1.-.75*strength
