"""P12 demo: make faces with our DCGAN and see what the discriminator thinks. Owner: Rija.

Run it from rija/m4_demo.ipynb: build_demo(G, D).launch(share=True) prints a public link.
Seed = which 100 random numbers G gets. Same seed -> same face. The blend slider walks in a straight
line from face A's numbers to face B's numbers (the DCGAN paper's "walking in the latent space").
"""
import numpy as np
import torch
import gradio as gr
from PIL import Image


def to_picture(x, size=256):
    """One image [3, 64, 64] with values in [-1, 1] -> a PIL picture, enlarged to size x size."""
    arr = ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr).resize((size, size), Image.NEAREST)


def build_demo(G, D, z_dim=100):
    device = next(G.parameters()).device
    G.eval()
    D.eval()

    def noise(seed):
        g = torch.Generator().manual_seed(int(seed))
        return torch.randn(1, z_dim, generator=g).to(device)

    @torch.no_grad()
    def make(seed_a, seed_b, blend):
        z = (1 - blend) * noise(seed_a) + blend * noise(seed_b)
        img = G(z)
        score = torch.sigmoid(D(img)).item()
        return to_picture(img[0]), f'{score:.2f}  (0 = surely fake, 1 = surely real)'

    def random_seed():
        return int(np.random.randint(0, 10000))

    with gr.Blocks(title='P12 DCGAN faces') as demo:
        gr.Markdown('## P12 · Faces made by our DCGAN (trained on CelebA, 64×64)\n'
                    'Move a seed to get a new face. The blend slider turns face A into face B step by step.')
        with gr.Row():
            seed_a = gr.Slider(0, 9999, value=0, step=1, label='Seed A')
            seed_b = gr.Slider(0, 9999, value=1, step=1, label='Seed B')
        blend = gr.Slider(0, 1, value=0, step=0.05, label='Blend: 0 = face A, 1 = face B')
        button = gr.Button('Random seed A')
        face = gr.Image(label='Generated face (64×64, shown bigger)', type='pil')
        score = gr.Textbox(label="Discriminator's score for this face")
        for control in (seed_a, seed_b, blend):
            control.change(make, [seed_a, seed_b, blend], [face, score])
        button.click(random_seed, None, seed_a)
        demo.load(make, [seed_a, seed_b, blend], [face, score])
    return demo


if __name__ == '__main__':          # python demo/app.py <checkpoint.pt>  (run from the repo folder)
    import sys
    sys.path.insert(0, '.')
    from src.models import DCGANGenerator, DCGANDiscriminator
    state = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
    G, D = DCGANGenerator(), DCGANDiscriminator()
    G.load_state_dict(state['G'])
    D.load_state_dict(state['D'])
    build_demo(G, D).launch()
