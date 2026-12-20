---
id: bits-api-s8-vision-speech
title: "Computer vision APIs, speech recognition APIs, and the Sophia robot case study"
sidebar_label: "4 · Vision, speech and Sophia"
sidebar_position: 4
slug: /bits/api-driven-cloud-architecture/session-8/vision-speech-and-sophia
description: "The session 8 deck in order, last part: computer vision tasks with image classification code, automatic speech recognition and its four stages with a spectrogram, and the Sophia robot case study that combines them, plus the exam and logistics announcements."
tags: [bits, api, computer-vision, speech-recognition, asr, case-study]
---

import Infographic from '@site/src/components/Infographic';

**In one line.** Vision turns pixels into labels, speech recognition turns sound into text, and a real product such as a social robot chains several of these AI services together.

:::tip Before you start
- [Natural language processing](/docs/bits/api-driven-cloud-architecture/session-8/nlp-and-transformers) for NLU and the `pipeline` call.
- Reading time about 35 minutes, plus 5 minutes for the code.
- After this chapter you can:
  - name the computer vision tasks and run image classification;
  - list the four stages of automatic speech recognition and say what a spectrogram shows;
  - trace a child's request through the Sophia robot, naming the AI service at each step.
:::

:::note Source and status
- Source: the class of 19 December 2026 and the deck "Lecture 8". **Headings are the slide titles, in deck order.**
- The code ran with Python 3.9, torch 2.2.2, transformers 4.51.3 and Pillow 11.3. The photograph was downloaded at run time.
- The speech code is on a **synthetic tone**, not on real speech. No speech recognition model was run.
- The deck's face recognition, restoration and robot images are reproduced as figures. Nothing was run on them.
:::

## In 30 seconds

- A phone camera finds your face to unlock the phone. A call centre turns each call into text. A small robot hears a child ask for a story, then tells one.
- Everyday example: a photograph of a pug is classified as "pug" with 99.69% confidence in the run below.
- Analogy: vision is the eyes, speech recognition the ears, NLP the understanding, text to speech the voice. A robot is these parts wired together.

## Words you will meet

| Term | Plain meaning | Tiny example |
| --- | --- | --- |
| Computer vision | Algorithms that process images and videos | Find the apple in a photo |
| Pixel | One value of an image | A number from 0 to 255 |
| ASR | Automatic speech recognition: speech to written text | Meeting transcription |
| Phoneme | A small unit of sound | The "p" in "pug" |
| Spectrogram | Frequencies over time | A tone that jumps from 440 to 880 Hz |
| Acoustic model | Links sound features to speech sounds | Sound pattern to phoneme |
| Language model | Vocabulary and grammar to prefer likely text | "recognise speech" over "wreck a nice beach" |
| Text to speech | Written text to spoken audio | The robot speaks the story |

## Computer Vision APIs

Computer vision APIs process and interpret visual information. A computer vision system uses cameras and digital images, with algorithms and trained models, to perform its tasks. An image is a grid of **pixel values**, and the models learn patterns from this numerical representation. The APIs let you use these models for **image classification** and **object detection**, among other tasks.

## Computer Vision

### Object detection and face recognition

<Infographic src="/img/bits-api/s8-cv-detect-face.png" alt="An apple inside a detection box with the definition of object detection, and a face with landmark points with the definition of face recognition" caption="Detection finds and locates things. Recognition identifies a person." />

- **Object detection** locates and identifies objects in an image or video. It is used in surveillance, robotics, and image and video analysis.
- **Face recognition** is a widely used application. It identifies a person's identity from facial characteristics, by extracting features. It is used to unlock devices and identify security threats.

### Feature extraction and image classification

<Infographic src="/img/bits-api/s8-cv-features.png" alt="A scatter plot before and after feature extraction, and a bubble chart of image classification models, with the definitions of feature extraction and image classification" caption="Feature extraction first, classification after." />

- **Feature extraction** is an essential part of applications that need computer vision to recognise objects in an image.
- **Image classification** is a fundamental task. It identifies the class an input image falls under.

### Restoration, tracking, reconstruction and colourisation

<Infographic src="/img/bits-api/s8-cv-restoration.png" alt="An old damaged photograph beside its restored version, with the definitions of image restoration, object tracking, scene reconstruction and colorization" caption="Four tasks, from repairing a photo to building a 3D model." />

- **Image restoration** includes image inpainting (repairing paintings or filling gaps), deblurring, pixel interpolation and denoising.
- **Object tracking** is a continuous task that tracks one or more objects over a sequence of frames.
- **Scene reconstruction** reconstructs a 3D digital version of a real-world object from pictures or scans. Example: a 3D model of a historical building made from old photos.
- **Colourisation** adds realistic colours to black and white pictures.

## CV Task -> Image Classification

The model is `facebook/deit-base-distilled-patch16-224`. The deck's code builds the image classification pipeline, gives it a picture URL and prints the result.

### Code you can run: classify a photograph

The deck passes the picture URL straight to the pipeline. In this run that call failed with `UnidentifiedImageError`: the server returned something that was not an image for a request with no browser-style identification. The block below downloads the picture itself with a `User-Agent` header, opens it with Pillow, and passes the image to the same pipeline.

```python
import io
import urllib.request
import warnings
warnings.filterwarnings("ignore")
from PIL import Image
from transformers import pipeline

url = "https://upload.wikimedia.org/wikipedia/commons/9/9a/Pug_600.jpg"
request = urllib.request.Request(url, headers={"User-Agent": "course-notes-example/1.0"})
image = Image.open(io.BytesIO(urllib.request.urlopen(request, timeout=30).read())).convert("RGB")
print("image size:", image.size)

clf = pipeline("image-classification", model="facebook/deit-base-distilled-patch16-224")
for r in clf(image, top_k=3):
    print(f"{r['label']:40} {r['score']:.4f}")
```

**Reading the output**

```text
image size: (600, 467)
pug, pug-dog                             0.9969
silky terrier, Sydney silky              0.0008
French bulldog                           0.0001
```

- The picture is 600 by 467 pixels, and the model gives "pug, pug-dog" 0.9969. The runners-up are 0.0008 and 0.0001, so the model is nearly certain. A wrong value would show a spread: for example three labels near 0.3.
- Scores add up to at most 1, because the classifier assigns probabilities across all 1,000 ImageNet classes. `top_k=3` prints the best three.

**Line by line**

- `urllib.request.Request(url, headers=...)` sets the header. Use a generic client name. Do not put personal details in it.
- `.convert("RGB")` makes sure the image has three colour channels, which the model expects.
- `pipeline("image-classification", model=...)` loads the model and its image pre-processing.

:::note Correction
The slide's call `image_classifier(url)` works only if the image server accepts the library's default request. If it fails with `UnidentifiedImageError`, fetch the image yourself as above.
:::

## Speech Recognition APIs

## Automatic Speech Recognition (ASR)

**ASR** converts spoken language into text. It is the foundational component of speech recognition systems and lets computers and devices "understand" and process human speech in real time or from recorded audio.

It is widely used in:

- virtual assistants (Siri, Google Assistant, Alexa);
- transcription services, for example turning a recorded meeting into text;
- call centres, which transcribe customer conversations.

## Key Features of ASR

<Infographic src="/img/bits-api/s8-asr-spectrogram.png" alt="Top: a 440 hertz waveform. Bottom: a spectrogram showing a bright line at 440 hertz that jumps to 880 hertz halfway through" caption="Top: raw sound. Bottom: the same sound as frequency over time. This is what the acoustic model reads." />

ASR works in four stages.

1. **Feature extraction.** The system captures audio features: phonemes (small sound units), tone, pitch and frequency, time-dependent acoustic patterns. A common representation is the **spectrogram**.
2. **Acoustic modelling.** Learns the relationship between the acoustic features and speech sounds, to recognise sound patterns and phonetic elements.
3. **Language modelling.** Applies linguistic rules, grammar, context and vocabulary to improve accuracy.
4. **Decoding.** Combines the acoustic and linguistic information to produce the most likely text output.

Modern ASR uses AI models, especially deep learning, to improve accuracy and to handle accents, background noise and varying speech speed.

**Challenges** named in the class: different accents, background noise, pronunciation differences, and overlapping speakers.

### Code you can run: the first stage on a synthetic tone

The block makes one second of sound that is a 440 Hz tone for the first half and an 880 Hz tone for the second half, plus noise. It cuts the sound into frames, takes a Fourier transform of each frame, and finds the strongest frequency.

```python
import numpy as np

rate = 8000
t = np.arange(0, 1.0, 1 / rate)
signal = np.where(t < 0.5, np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 880 * t))
signal = signal + 0.1 * np.random.default_rng(0).standard_normal(len(t))

frame, hop = 400, 200
window = np.hanning(frame)
frames = np.stack([signal[i:i + frame] * window for i in range(0, len(signal) - frame, hop)])
spec = np.abs(np.fft.rfft(frames, axis=1))
freqs = np.fft.rfftfreq(frame, 1 / rate)
peak = freqs[spec.argmax(axis=1)]
energy = (frames ** 2).sum(axis=1)

print("frames:", frames.shape[0], " frequency bins:", spec.shape[1])
print("peak frequency in frame 10 :", peak[10], "Hz")
print("peak frequency in frame 30 :", peak[30], "Hz")
print("frames near 440 Hz:", int((abs(peak - 440) < 21).sum()), " near 880 Hz:", int((abs(peak - 880) < 21).sum()))
print("mean energy per frame:", round(float(energy.mean()), 2))
```

**Reading the output**

```text
frames: 38  frequency bins: 201
peak frequency in frame 10 : 440.0 Hz
peak frequency in frame 30 : 880.0 Hz
frames near 440 Hz: 20  near 880 Hz: 18
mean energy per frame: 76.43
```

- 8,000 samples a second, frames of 400 samples with a step of 200, give 38 frames. Each frame has 201 frequency bins.
- Frame 10 (in the first half) peaks at 440 Hz and frame 30 (in the second half) at 880 Hz. The program found the tone change from numbers alone, which is the idea behind feature extraction.
- 20 frames sit near 440 Hz and 18 near 880 Hz. The remaining frames straddle the switch or are off by more than 21 Hz.

**Line by line**

- `np.hanning(frame)` tapers each frame so its edges do not create false frequencies.
- `np.fft.rfft` gives the strength at each frequency. `rfftfreq` gives what each bin means in hertz.
- `spec.argmax(axis=1)` picks the loudest bin per frame.

:::warning Not a speech recogniser
This block is only the feature stage, on a pure tone. Real speech needs the acoustic model, language model and decoder, which were not run here.
:::

## Case Study: Sophia Robot by Hanson Robotics

<Infographic src="/img/bits-api/s8-sophia.png" alt="Little Sophia educational robot with labels: wide range of facial expressions, interactive chat, interacts with kids teaching STEM coding and AI, walks, facial tracking and recognition, tells stories jokes plays games sings, AR function to take a selfie, programmable with Blockly and Python" caption="One robot, many capabilities. Match each label to an AI service." />

The case study shows how **multiple AI capabilities combine into a single intelligent application**. The small robot is called **Little Sophia**, an educational robot. It is a human-like social robot developed by Hanson Robotics, which interacts with users using AI, NLP, computer vision and robotics.

Its capabilities:

| Capability | What is behind it |
| --- | --- |
| Wide range of facial expressions | Actuators and a control system produce the expression |
| Interactive chat with the user | ASR, NLU, a conversational model |
| Facial tracking and recognition | Computer vision detects the face and locates people |
| Interacts with kids while teaching STEM (science, technology, engineering, mathematics), coding and AI | Teaches programming through interactive exercises, games and conversation |
| Tells stories, jokes, plays games, sings | Language model and speech |
| Augmented reality (AR) function | Lets users take a perfect selfie |
| Programmable with Blockly and Python | Blockly is a visual programming system where users build programs by connecting blocks. Python is a text-based interface |
| Walks | Robotics |

If a user tells a joke, the robot responds by smiling. It can recognise a person and make learning more interactive.

### The path of one request

<Infographic src="/img/bits-api/s8-sophia-flow.png" alt="Pipeline: child asks for a story, microphone, ASR, NLU, language model, text to speech, robot speaks, with computer vision and actuators attached" caption="Camera and actuators work alongside the speech chain." />

A child asks the robot to tell a story.

1. The **microphone** captures the speech.
2. The **ASR** model converts the speech into text.
3. The **NLU** model identifies the intent.
4. The **language model** generates a story.
5. The **text-to-speech** system converts the story into audio.
6. At the same time the robot produces **facial expressions and gestures**.

Each capability integrates into one intelligent application: NLP, computer vision, speech recognition and robotics together.

## Announcements and exam notes

- **EC-2 syllabus** is contact session 1 to contact session 8, up to the end of this session.
- The paper is **scenario based**. A sample paper, the kind given to other batches, will be uploaded after the class, with an announcement.
- **Programming** is possible in the sense of small snippets: proto3, gRPC and REST API endpoints, as covered in the earlier sessions.
- **Quizzes.** The quiz settings were enabled for those who asked. Complete the quiz within the time, because the settings are hard to change again. Anyone who missed the attempt should be told, and the time extended for them.
- **Slides** are uploaded for contact sessions 1 to 8.
- **Assignments** and the midterm are being graded. They will take some time, and you will be notified. Check the portal.
- There is **no session next week**. The next week is the exam week. The class meets again after the exams.

:::warning Not verified
Dates for the exam and the sample paper were not stated beyond "upload today" and "next week is exam". Check the portal for the actual dates.
:::

## Common mistakes

- **Passing the image URL and trusting it works.** Some servers refuse default requests. Fetch with a header and open with Pillow.
- **Calling a confident label proof.** The pug score is 0.9969, but a photograph unlike the training images could still be mislabelled.
- **"Speech recognition is only the acoustic model."** It needs all four stages.
- **Thinking a robot is one model.** Sophia chains ASR, NLU, a language model, text to speech, vision and actuators.

## Practice questions

<details>
<summary><strong>Q1 (Easy).</strong> Differentiate object detection from image classification.</summary>

Classification gives a class for the whole image. Detection locates and identifies objects inside it, so one image can give several objects with positions.

</details>

<details>
<summary><strong>Q2 (Easy).</strong> Name the four ASR stages.</summary>

Feature extraction, acoustic modelling, language modelling, decoding.

</details>

<details>
<summary><strong>Q3 (Medium).</strong> Why does the spectrogram make the 440 Hz to 880 Hz change obvious when the raw waveform does not?</summary>

The waveform shows amplitude over time, so a doubled frequency just looks like faster wiggles. The spectrogram turns each short frame into strength per frequency, so the energy shows as a bright line at one frequency that moves to another.

</details>

<details>
<summary><strong>Q4 (Medium).</strong> Which AI services does Sophia use to tell a child a story? Give the order.</summary>

Microphone, ASR, NLU for intent, a language model to write the story, text to speech for audio, with actuators for expression running alongside.

</details>

<details>
<summary><strong>Q5 (Stretch).</strong> A call centre wants to transcribe calls with many accents and background noise. Which stage is hardest and what would you test?</summary>

Acoustic modelling and decoding are hardest under accents and noise. Test several ASR models on a sample of real recordings, compare error rates per accent and noise level, and check whether the model supports fine-tuning on your data.

</details>

## Go deeper

- Hugging Face image classification and automatic speech recognition task pages. Not re-opened for these notes.
- Hanson Robotics' page on Little Sophia. Not opened for these notes.

## Check yourself

- I can list the computer vision tasks and run image classification.
- I can name the four ASR stages and read a spectrogram.
- I can trace a request through the Sophia robot and name the service at each step.
- I know what the EC-2 paper covers and its format.

## Where to go next

Next: the [Session 8 revision sheet](/docs/bits/api-driven-cloud-architecture/session-8/cheatsheet). The following session moves to language models. Related: [natural language processing](/docs/bits/api-driven-cloud-architecture/session-8/nlp-and-transformers).
