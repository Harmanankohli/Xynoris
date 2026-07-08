import sys
sys.path.insert(0, "scripts")
from _apply_eli5 import apply

repl = {
"docs/genai/multimodal/any-to-any-generation.md": {
63: "The key idea is one shared understanding driving many output types. Imagine a single smart friend who can speak, draw, sing, and make videos — all from one brain. You ask them to 'draw me a cat' (text to image) or show a photo and ask 'what's in this?' (image to text). They use the same understanding but switch into 'drawing mode,' 'writing mode,' or 'singing mode' depending on the request. That is an any-to-any model: one shared brain, many output hands.",
99: "The idea is to turn an image into a sequence of discrete tokens, just like words. Think of an image as a grid of tiny colored tiles, each picked from a fixed box of 4,096 colors (**VQ-VAE codebook**). The model draws the image tile by tile, exactly as it writes words one by one, so the same machinery handles text and images. The limitation is that each tile must be one of those fixed colors, so fine details like hair strands or small text blur — the model literally runs out of color options.",
111: "The alternative is to start from pure static and clean it into a photo. Instead of placing tiles, start with a TV showing pure noise **x_T** and ask the model to 'clean it up' over and over, removing a bit of fuzz each round. After 25–50 rounds a sharp photograph emerges, guided by the brain's understanding of your request. The **diffusion decoder** takes longer than tiling, but looks photorealistic because it is not limited to a fixed palette of colors.",
},
"docs/genai/multimodal/diffusion-models.md": {
39: "The core idea is that you can add a known amount of noise in one step. Picture a photograph slowly being covered by TV static — one grain at a time. By step **T** the photo is pure fuzz. The clever part is you can compute *exactly* how noisy the image is at any step **t** without replaying every prior step: just mix the original photo with the right amount of noise, controlled by **\u03b1_t**. So during training you can jump to any point along the corruption process in a single shot.",
59: "The reverse process is just learning to predict the noise that was added. Imagine playing the static-covered photo backward: each step removes a little more fuzz. The model's job is to guess *what noise was added* at each step — not recreate the whole photo at once. During training it sees a noisy image **x_t**, predicts the noise **\u03b5**, and we compare that guess to the real added noise. Better guesses mean it can un-static any image starting from pure fuzz.",
117: "The trick is to blend an obedient artist with a free one. Think of two artists: one paints whatever comes to mind (unconditional), the other paints exactly what you described (conditional). **Classifier-free guidance** takes the unconditional guess and the conditional guess, then steps *extra far* toward the conditional one. The **guidance scale w** is a volume knob — turn it up and the model follows your prompt more closely but with less variety; turn it down and images are more creative but drift from your description.",
},
"docs/genai/multimodal/flow-matching.md": {
48: "The key idea is a velocity field that points from noise straight to data. Imagine a field of wind arrows on a map — each arrow tells you which way and how fast to move at that spot. That is the **velocity field v_t(x)**. Starting from a random noisy point and following the arrows, you drift smoothly toward a clean image. Unlike diffusion, which jiggles randomly each step, flow matching gives a straight, predictable route from noise to data.",
68: "The idea is to define the path as a straight line between noise and image. Think of a line between a dot of random noise **x_0** and a dot for a real photo **x_1**. At any point **t** along it, you are partway between the two. The model just learns to predict 'which direction should I move?' — and the answer is always the simple straight-line direction **x_1 \u2212 x_0**. Because the answer is so clean, training is fast and the path is short.",
106: "Training is like coaching someone along a route: 'start here, walk that way, arrive at the photo.' The **loss** is simply the gap between where the model *says* to go and the true straight-line direction. At generation time you start from random noise, take one big step in the learned direction, and arrive at a clean image. Because the path is nearly straight, even a single large step gets you about 90% of the way.",
},
"docs/genai/multimodal/multimodal-rag.md": {
71: "The key idea is to keep each patch of a page as its own searchable token. Imagine a document page as a grid of tiny stickers. Instead of squishing the whole page into one number, **ColPali** keeps each sticker separate. When you search 'Q3 revenue,' every word in your query looks across all stickers and finds its best match; those matches are summed into a final score. So the system can locate the exact corner of a page that answers you, even when the rest is logos and charts.",
},
"docs/genai/multimodal/speech-audio.md": {
65: "The point is to warp frequencies to match human hearing. Your ear doesn't hear all pitches equally — it tells a low rumble from a mid voice easily, but struggles with two very high whistles. The **Mel scale** stretches the frequency axis to match this: low frequencies get many bins, high ones few. Converting raw waves into a Mel spectrogram gives the model a picture that emphasizes the parts of sound people care about, making speech recognition far easier.",
},
"docs/genai/multimodal/text-to-image.md": {
66: "The key idea is to feed the model both a text and an image cue through separate channels. Imagine painting with two instruction sets in front of you: a written description ('a cat on a windowsill at sunset') and a reference photo of the style you want. **IP-Adapter** gives the model two attention pathways — one reads the text, the other studies the photo — and their suggestions are added together. The result follows both your words and the photo's look, with neither drowning out the other.",
79: "The trick is to freeze the big model and bolt on a tiny update. Instead of rewriting the model's whole brain (millions of numbers), **LoRA** freezes it and attaches two small sticky notes that together capture the new skill. Each note is a thin rectangle — **B** and **A** — holding only a few thousand numbers instead of millions. The model reads the big brain plus the tiny notes; the notes are small enough to swap in and out, so you can give new styles or subjects without retraining everything.",
},
"docs/genai/multimodal/video-generation-world-models.md": {
85: "The key idea is a straight noise-to-video path you leap along. Imagine a handful of TV static and a stack of movie frames. **Flow matching** draws an invisible straight line between the static and the frames, then teaches a model the speed and direction to travel that path. The **velocity v** is simply 'go from the noise toward the real video frame as fast as possible.' Because the path is straight, you need only a few big leaps instead of hundreds of tiny steps — that is why flow matching is faster for video.",
},
"docs/genai/multimodal/video-understanding.md": {
133: "The idea is that answering about an event means gathering evidence across frames. Think of watching a clip and asking 'what happened after the ball bounced?' To answer, your eyes check *every frame* to track the ball. **Temporal attention** does the same: each frame asks all others 'show me what you have,' and the frames holding the ball's path answer loudest. The model links the bounce frame to the wall-hit frame, answering even though no single frame tells the whole story.",
},
"docs/genai/multimodal/vision-language-models.md": {
96: "The key idea is to arrange images and texts by meaning so matches sit close. Imagine a big room where every photo and every sentence is a dot. **CLIP** learns to pull matching photo-sentence pairs together and push non-matches apart — like seating party guests next to the person they came with. The **InfoNCE loss** is the rule: 'pull this photo toward its caption and away from every other caption.' After training the room is organized by meaning, so you find a dog photo by standing near the sentence 'a photo of a dog.'",
},
"docs/genai/multimodal/vla-robotics-foundation-models.md": {
173: "The key idea is to start from random motion and denoise it into a smooth action. Imagine teaching a robot arm to pick up a cup by showing a video and saying 'grab the cup.' The **diffusion policy** starts with random arm movements (noise) and gradually cleans them up — step by step the path becomes a smooth reach-and-grab. Conditioned on what it sees and what you said, the model predicts which noise to remove at each step. Because it uses diffusion, it can imagine several valid grasps and pick the best.",
},
}
for f,r in repl.items():
    apply(f,r)
    print("applied", f)
