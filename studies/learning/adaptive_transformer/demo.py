"""Small standalone example using only PyTorch, including checkpoint / inference."""
from io import BytesIO

import torch
from block import AdaptiveTransformerBlock, UpdateController


def demo():
    torch.manual_seed(12)
    torch.set_num_threads(2)
    net = AdaptiveTransformerBlock(width=32, heads=4, hidden=64, dropout=0.)
    opt = torch.optim.AdamW(net.parameters(), lr=.0025, betas=(.9, .98))
    control = UpdateController(net, mode='adaptive')
    # Synthetic regression used only to demonstrate the API.
    w = torch.randn(32, 32) / 32**.5
    for step in range(1, 193):
        x = torch.randn(16, 10, 32)
        target = x + (x @ w).tanh()
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(net(x), target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        control.step(opt)  # Includes the AdamW step.
        if step % 16 == 0:
            count = sum(int(b.enabled.sum()) for b in control.banks)
            print(f'After step {step}: loss={loss.item():.4f}, next window active={count}/6')
    checkpoint = BytesIO()
    torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(),
                    controller=control.state_dict()), checkpoint)
    checkpoint.seek(0)
    state = torch.load(checkpoint, weights_only=True)
    inference = AdaptiveTransformerBlock(32, 4, 64).eval()
    inference.load_state_dict(state['model'])
    with torch.no_grad():
        assert torch.equal(net.eval()(x), inference(x))
    print('Inference parity passed.')


if __name__ == '__main__':
    demo()

