# Marlow — coursework report

Student: Sevde Daloglu

Group: 11-413a

Repository: https://github.com/sevdedaloglu/marlow

Marlow is a prototype for a small music service that runs on one computer. The neural nets are used as published. They are not fine-tuned here. The recommender is fit on a public play-count table, because that is the recommendation task, not a pretrained network.

Libraries, on purpose from more than one family: Hugging Face Transformers, Keras Applications (TensorFlow), and PyTorch via torchvision. The recommender uses scikit-learn.

Measured on this machine, CPU only. Times below are from those runs.

## 1. Listener notes (text)

### Library

Hugging Face Transformers. `pipeline("text-classification")` loads the tokenizer, the model, and the label map in one place. The same cache is reused after the first download, so a later run does not need the hub.

### Model

`j-hartmann/emotion-english-distilroberta-base`. DistilRoBERTa is a distilled RoBERTa: fewer layers, same style of subword tokens and a classification head. This checkpoint was trained by its authors on English emotion data. The head used here has seven labels: anger, disgust, fear, joy, neutral, sadness, surprise.

It was chosen instead of a positive/negative sentiment head because a music note is often not a review. "The encore just ended" and "they cut our set" are both strong, and they are not the same feeling. The checkpoint is small enough for CPU. The first load took 58 seconds, almost all of it download and disk. After that, a short note took 102 ms the first time and 16–19 ms after the weights were warm.

### Data

Inference input is one raw string. The tokenizer splits it into subwords, pads, and truncates. We do not build a training set.

The authors' training data is an emotion-labeled English corpus. We never reload it. Our five notes are written for this demo, not taken from that corpus.

### Quality

The model returns a probability for every label. That number is confidence, not proof.

| Note | Top label | Confidence |
| --- | --- | --- |
| The encore hit and I just stood there, grinning at an empty stage. | joy | 63.9% |
| They cut our band from the festival and did not even write back. | anger | 48.2% |
| Walking home with the headphones on, the street felt quieter than it was. | neutral | 33.2% |
| That bass line still lands in my stomach before the chorus does. | disgust | 43.4% |
| I have no idea what this song is about, and I like that. | joy | 57.6% |

![Figure 1. Emotion labels from apps/emotion_text.py on this computer.](figures/emotion.png)

Four of the five read the way a person would. The bass-line sentence does not: the body reaction was meant as excitement, and the model said disgust. Neutral on the walking-home line is also low confidence (33%), so the runner-up matters. A production check would be a labeled sample of real listener notes, with per-class precision and recall, plus the milliseconds and CPU of each call. We did not re-score the authors' test set.

### Implementation

One script, `apps/emotion_text.py`. It prints the top label and writes `outputs/emotion_text.json`. There is no server. CPU is enough. The useful efficiency fact is the gap between the cold load (about a minute) and a warm note (under 20 ms). A service should load the model once, not once per request.

## 2. Spoken lines (audio)

### Library

Hugging Face Transformers again, so text and speech share one loading style. The task is synthesis: text in, a waveform out. Transcription would answer a different product question.

### Model

`facebook/mms-tts-eng`, a VITS network from Meta's Massively Multilingual Speech project, English checkpoint. A tokenizer turns characters into ids. The network predicts a waveform in one pass (not token by token like a chat model). VITS trains a generator against a discriminator so the wave sounds like speech; we only run the generator.

Why this checkpoint: it is a real local voice, English, and smaller than a multi-speaker studio model. Load was 18 seconds. Sample rate is 16 kHz.

### Data

Inference input is a string. Output is mono 16-bit PCM in a wav file.

The authors trained on paired speech and transcripts from the MMS collection. We do not have that audio, and we do not retrain.

### Quality

Speech synthesis is usually scored with a listening test (MOS) or with a distance between spectrograms. We did not run a listening panel. What we measured is whether a file appears and how the synthesis time compares with the audio length (real-time factor, under 1 means faster than playback):

| Line | Audio | Synthesis | Real-time factor |
| --- | --- | --- | --- |
| Your evening queue is ready. Three artists you have not played this month. | 4.93 s | 1.44 s | 0.29 |
| Low battery. The rest of this record can wait until the train. | 4.19 s | 1.17 s | 0.28 |

![Figure 2. Waveform of the first spoken line, outputs/voice/line_1.wav.](figures/waveform.png)

Both files are in `outputs/voice/`. They are intelligible English on a spot check. A product metric would be whether people replay the spoken prompt or mute it. An infrastructure metric is the real-time factor and the RAM held after load.

### Implementation

`apps/speech_synth.py` writes the wav with the standard library. No extra audio server. On this CPU the model is faster than real time, so a short prompt can be ready before a screen would finish drawing it. Long pages of text would still be batched rather than synthesized in the request path.

## 3. Still photo (image)

### Library

Keras Applications on TensorFlow. `MobileNetV2(weights="imagenet")` is a published classification network with a known preprocessing function. Keras is the second framework family in this project, separate from Hugging Face.

### Model

MobileNetV2 is a stack of depthwise-separable convolutions with inverted residuals. The image is resized to 224×224, scaled the way the checkpoint expects, and one forward pass produces 1,000 ImageNet class probabilities. There are no boxes.

It was chosen because a music app still has to name a photo (a sleeve, a pet in a story, a poster) and detection is a heavier problem than this prototype needs. The network file is about 14 MB. Load plus weight download was 2.8 seconds once the file started arriving. The first forward pass on CPU took 1.8 seconds. A second call is the number that would matter in a service; the first includes allocator warmup.

### Data

Inference input is one RGB image, here `samples/dog.jpg` (the PyTorch Hub sample photo of a white dog). Preprocessing is resize, array conversion, and `preprocess_input` (the MobileNet scaling, not a raw 0–255 tensor).

Training data is ImageNet: about 1.2 million images, 1,000 classes. We use the released weights only.

### Quality

Published ImageNet top-1 for this Keras checkpoint is about 71%, top-5 about 90%. We did not rerun ImageNet. On the sample photo the top five were:

| Rank | Label | Probability |
| --- | --- | --- |
| 1 | Samoyed | 58.6% |
| 2 | Pomeranian | 10.1% |
| 3 | Arctic fox | 6.7% |
| 4 | wallaby | 2.4% |
| 5 | keeshond | 2.2% |

![Figure 3. The photo passed to MobileNetV2, samples/dog.jpg.](../samples/dog.jpg)

![Figure 4. Top five ImageNet classes from apps/image_classify.py.](figures/image.png)

The top class is a dog breed and matches the picture. The fox and the wallaby are the usual nearby mistakes when the coat is pale. A product check is "did the person accept the label." An infrastructure check is milliseconds per photo and whether the TensorFlow runtime stays resident.

### Implementation

`apps/image_classify.py`. One image, top five printed. No augmentation, no training loop. MobileNetV2 is the small end of Keras Applications, which is why a laptop CPU can finish a photo in about two seconds even on a cold pass.

## 4. A short clip (video)

### Library

torchvision, which is the PyTorch vision stack. OpenCV reads frames and writes the overlay. The network itself is not an OpenCV algorithm.

### Model

DeepLabV3 with a ResNet-50 backbone (`deeplabv3_resnet50`, default torchvision weights). A backbone makes feature maps, an atrous spatial pyramid pools them at several rates, and a head predicts a class for every pixel. The default weights use the 21 PASCAL VOC classes (person, car, bicycle, and so on), with a COCO-pretrained backbone.

This is a different job from the photo classifier. The photo model names the whole image. This one paints regions. It was not asked to find boxes, and it was not asked to recognize a song.

Why this network: the weights are a single download (161 MB), the class list is fixed, and it runs on CPU if we do not touch every frame.

### Data

Inference input is `samples/street.avi`, the OpenCV sample clip `vtest.avi`: 768×576, 795 frames, people walking outdoors. Each sampled frame is converted to RGB, resized and normalized by the weight preset, then the label map is resized back with nearest-neighbor so class ids stay integers.

Training data for the head is PASCAL VOC (about 20 object classes plus background). We do not train.

### Quality

The usual paper metric is mean intersection-over-union on VOC. We have no VOC labels for this clip, so that number is not computed here. What we measured:

- 24 frames sampled evenly across the 795, not all of them.
- 41.2 seconds of inference, 1.72 seconds per sampled frame.
- Of the labeled pixels, about 97.6% are background and 2.0% are person. No other class reached 0.5%.

![Figure 5. One segmented frame. People are painted; the street stays background.](../outputs/scenes/overlay_frame.jpg)

That fits the clip: small figures on a street, not a close-up. A product metric for a concert upload would be whether the overlay matches what a person sees. An infrastructure metric is seconds per frame. At 1.72 seconds a frame, a full 795-frame pass would be about 23 minutes on this CPU, which is why the script samples.

### Implementation

`apps/video_segments.py` writes `outputs/scenes/overlay.mp4` and one still. Frames are processed one by one, in the order sampled, with no batching. A GPU, or a smaller backbone, would be the production change. The codec is `mp4v` so the file opens in ordinary players.

## 5. Local chat model

### Library

Hugging Face Transformers. The weights are Qwen's, loaded with `from_pretrained` from disk or from the hub. There is no Ollama process and no request to a chat vendor.

### Model

`Qwen/Qwen2.5-1.5B-Instruct`. Decoder-only transformer. This checkpoint's config: 28 layers, hidden size 1536, 12 attention heads, 2 key/value heads (grouped-query attention), vocabulary 151,936, context up to 32,768 tokens. About 1.5 billion parameters. The instruct copy was trained by Alibaba to follow a chat template. We run it in float32 on CPU so it does not depend on a GPU or on 4-bit kernels. Generation is greedy (`do_sample=False`) and capped at 120 new tokens, so a second run of the same prompt matches. A cap of 80 cut the second answer off mid-sentence, which is why the cap is 120 and not lower.

Why 1.5B and not a 7B model: the course note points at a few billion parameters so the model can live on a student machine. 7B in float32 is about 28 GB of weights. 1.5B in float32 is about 6 GB of RAM while it runs, which this computer can hold. The script still accepts the hub id, so a larger Qwen checkpoint can be swapped in without rewriting the prompts.

### Data

Inference input is a list of chat messages. The tokenizer applies Qwen's chat template. Output is the new string after the prompt.

Training, done by the publisher, is a large web and instruction mixture. We do not download that mixture and we do not fine-tune.

### Quality

Language models are compared with perplexity and with suites such as MMLU. We did not run those suites. Local checks that matter here are: the answer stays on the question, the speed in tokens per second, and whether a load from disk finishes. From the local weight file the load took 8–9 seconds. Greedy decoding on CPU produced about 4 tokens per second.

Prompt: how should a music app greet someone who has not played anything yet?

> A music app could greet someone with "Welcome to our platform! Explore and discover your favorite songs today!" or "Let's create some unforgettable memories together."

![Figure 6. Both answers from apps/local_llm.py, Qwen2.5-1.5B on CPU.](figures/llm.png)

32 tokens, 7.9 seconds. It answers the question. It also talks about "our platform," which is a generic product, not a feature Marlow measured.

Prompt: one risk of only recommending the most played songs, and one way to reduce it. The model names a narrow shelf and boredom, then suggests using taste and genre as well as popularity, plus a rating control. 120 tokens, 28.2 seconds, and the cap still stops it mid-sentence at "can help refine." The full text is in `outputs/local_llm.txt`. This is the same risk the recommender section measures as catalog coverage. The useful failure mode is a fluent answer that invents a feature or runs into the token cap. Greedy decoding makes that easier to notice, because the text does not change between runs.

### Implementation

`apps/local_llm.py`. If `models/Qwen2.5-1.5B-Instruct/model.safetensors` is present, that folder is used. Otherwise Transformers downloads the hub repo. The model is loaded once, then both prompts are answered. About 4 tokens per second is the efficiency number on this CPU. A service would keep the process alive. Starting it per click is the slow part.

## 6. Recommender

The service is artist recommendation on the HetRec 2011 Last.fm 2K extract.

| Table | Role |
| --- | --- |
| `artists.dat` | id, name, url |
| `user_artists.dat` | listener, artist, `weight` (play count, not a star rating) |
| `tags.dat` | tag id and the tag text |
| `user_taggedartists.dat` | who applied which tag, with a day, month, and year |
| `user_friends.dat` | directed friend links |

Counts: 1,892 listeners, 17,632 artists, 92,834 play rows, 11,946 tags, 25,434 friend links. The play rows have no time column, so we cannot build a "what happened next week" split.

### Content-based

Each artist becomes a bag of tags. Tags that describe the listener rather than the music are dropped (`seen live`, `favorites`, and a short list of the same kind). A tag can be repeated up to three times when many people applied it. Those documents go through TF-IDF (`min_df=2`), which leaves 3,982 tokens. A listener is the play-weighted average of the artists they already played, with `log1p` on the play count. Cosine similarity against every artist produces the shelf.

This works for a listener who has tags and no lookalikes. It cannot see taste that tags never mention. On this extract it is only a little better than the global chart.

### Collaborative filtering

Play count is implicit feedback. A 10,000-play artist is not "five stars"; it is obsession or a shared speaker. Counts are compressed with `log1p`, then a listener–artist matrix is factored with truncated SVD, 32 components, seed 22. Those 32 components capture 21.4% of the variance in the log-play matrix. The score is the dot product of the listener factors and the artist factors. Artists already played are removed.

This is matrix factorization, not "find the 20 nearest listeners and average their stars." It is fast at request time: 32 multiplies per artist, after the factors exist.

### Blend

Scores from SVD and from tags are each scaled to 0–1 on that listener, then added with weights 0.7 and 0.3. The weights were fixed before looking at the test numbers. If a listener is unknown to SVD and has no tag profile, the blend falls back to the chart. That is the cold start path, and a unit test checks it.

A second shelf, `hybrid_diverse`, walks the top 80 blended artists and refuses a third artist with the same primary tag until the list has 10 names. The cap was also fixed in advance.

### Shelves that are not models

- **Chart.** Rank by `(number of listeners) * log1p(median play count)`. One person looping a private name does not own the chart.
- **Friends.** Sum of `log1p` play counts over friend links, excluding artists the listener already has. If the listener has no friend who appears in the play table, the chart is used instead.
- **Also played.** Other artists that share at least three listeners with a seed artist, divided by `log1p` of how many people play the other artist. The "at least three" cut stops a private name from echoing one person's own history.

### What a run looks like

Listener 1023's heaviest plays are Britney Spears, Christina Aguilera, Madonna, Lady Gaga, and Katy Perry. The tag shelf stays in dance and pop (Kristine Elezaj, Willow Smith, Fergie). The SVD shelf stays in pop but names people they have not already saturated (Adam Lambert, Robyn, Miley Cyrus). The blend is in between (Robyn, Miley Cyrus, Jennifer Lopez, Kelly Clarkson, La Roux). With the tag cap, La Roux, BoA, and Mariah Carey move up, so the five names are not all tagged `pop`. Friends add Taylor Swift and Ashley Tisdale. The global chart, once their own hits are removed, is The Beatles, Paramore, Radiohead, Muse, Coldplay: popular, and not their shelf. "Listeners who play Britney Spears" returns Lady Gaga, Rihanna, Katy Perry, Christina Aguilera, Beyoncé.

### Offline scores

For every listener with at least 12 artists, 20% of their artists are hidden (seed 22), at least five stay visible. Models are fit only on the remaining rows. 1,869 listeners are scored. A hit is a hidden artist in the top 10.

| Method | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage |
| --- | --- | --- | --- | --- |
| Chart | 0.065 | 0.066 | 0.078 | 0.2% |
| Friends | 0.120 | 0.121 | 0.148 | 16.2% |
| Tags | 0.070 | 0.071 | 0.077 | 18.4% |
| SVD | 0.159 | 0.160 | 0.194 | 2.4% |
| Blend | 0.176 | 0.178 | 0.212 | 8.7% |
| Blend, tag cap | 0.159 | 0.160 | 0.198 | 9.0% |

![Figure 7. Shelves for listener 1023 and the holdout table, from musicrec.demo.](figures/recsys.png)

No scored listener lacked a usable friend link, so the friend shelf did not fall back to the chart in this split. Coverage is the share of training artists that appeared in at least one top 10.

The blend is the best of the six on precision, recall, and NDCG. The tag cap gives back that gain and barely widens the catalog. Tags alone almost tie the chart on accuracy and touch far more artists. SVD is accurate and narrow. Friends sit in the middle and are the widest personalized shelf.

These are not online numbers. A hidden artist is "they did play this," which is not "they would have clicked it tomorrow."

### Problems

**Cold start.** A new listener has no row in the matrix, so SVD and the tag profile are empty and the chart is returned. A short picker (five artists, skippable) would give the tag model something to average. The cost is people leaving during signup. The practical version is the chart on first open, and a picker that can be dismissed. We implemented the chart fallback, not the picker.

**A hit-only shelf.** SVD's top 10s touch 2.4% of the catalog. The chart touches 0.2%. Listeners then see the same famous artists, and a new artist cannot surface. The tag cap was a direct attempt to force variety. On this split it cut NDCG from 0.212 to 0.198 and moved coverage only from 8.7% to 9.0%. A hard cap is a weak lever here. A better one is a reserved slot for a lower-ranked artist, judged by whether people play it, not only by whether the accuracy number drops. Accuracy and variety should be separate lines on a dashboard. We should not "fix" variety by hiding the accuracy drop.

**Play count is a dirty signal.** Weight is not a rating. A party, a child, or a skipped-but-counted stream all look like love. `log1p` stops a single counter from going to infinity. It does not know why the counter moved. A cleaner product signal is a finish or a save, stored the same way offline and online so the factors and the app are not reading different definitions of "played."

**Tags are thin.** After the stop list, content barely beats the chart. Many artists are tagged once, or with a city, or with another artist's name. Plot-style text (a short bio) would be a stronger document than these tags. Until that exists, tags should not be the only model.

**Slow paths, stale factors.** Scoring one listener with 32 factors is cheap. Rebuilding the SVD and the TF-IDF matrix inside a request would not be. They are built in the fit step. The cost is staleness: a play from this afternoon is invisible until the next fit. A nightly fit is enough for a course-scale catalog. Rebuilding on every play would be fresher and would waste CPU. The same fit code should be what a later service calls, so the offline score and the served score stay the same kind of number.

**"Also played" on a private name.** If only one person has played an artist, their other artists look like a pattern. The shelf ignores pairs with fewer than three shared listeners. The leftover problem is famous artists still crowding the list. Dividing by `log1p(listeners)` is a damper, not a cure.

### What the service would want, and what this actually is

A music product wants longer sessions, a return visit on day 7, and a catalog where more than a handful of artists get heard. The number a team can move this week is often clicks on the shelf. Those pull in opposite directions: the chart and the SVD shelf click well in the offline proxy and starve the catalog. The blend is the best proxy we measured, and it still only touches 8.7% of artists.

We can say, on a fixed random holdout, that the blend beats the chart, the friend list, tags alone, and SVD alone. We cannot say that Marlow would raise retention. That needs an online comparison we did not run. The offline table is the evidence that the code ranks held-out plays, not a business result.

### Checks in the repo

![Figure 8. unittest of the recommender. Four tests, all passing.](figures/tests.png)

`tests/test_recommender.py` checks that the tables load, that a personalized list does not repeat artists already played, that an unknown listener gets the chart, and that hidden artists are absent from the training rows.
