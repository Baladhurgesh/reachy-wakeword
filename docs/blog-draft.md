# Draft: a “Hey Piko” wake word that hears the robot’s mic

Status: rough draft. Numbers below are from one speaker, one room, and one
Reachy Mini Wireless. They are not a general accuracy claim.

## What this is

Reachy Mini can already listen for a stock phrase with Sherpa. This note is
the path we used when we wanted our own phrase, “Hey Piko”, running offline
on the robot’s CPU.

Training lives in a separate Apache-2.0 repo,
[reachy-wakeword](https://github.com/Baladhurgesh/reachy-wakeword). The robot
app only receives three ONNX files and a manifest of checksums. Sherpa stays
installed. The custom detector is opt-in.

## Synthetic speech was not enough

The first model was trained on Piper voices saying “hey piko”. Two problems
showed up.

Piper’s English phonemizer split the name. The clips sounded like “hey pee”,
a pause, then “koh”. We stopped that by rewriting the `p ˈ i ː k` sequence so
the name stays one word, and we dropped spellings such as “hey, pico” from the
positive list.

After that fix, playing a synthetic clip at the robot still woke it. Saying
the phrase into the room did not. The listener path was fine. The training
audio did not sound like the Reachy microphone.

## Record what the robot hears

We recorded on the Reachy mic while the listener was stopped, so the robot
would not talk over the take. Three sessions, 45, 90, and 120 seconds, were
cut into short phrases. The keeper rule was simple: a burst of speech between
about 0.4 and 1.3 seconds, not a quiet rustle. That left 89 clips.

Eight clips are held out. The other 81, plus augmented copies of them, are
the entire positive set. There are no Piper positives.

Augmentation is a random room impulse response and a random AudioSet clip,
with the noise 12–24 dB under the voice. After the room filter, the voice is
put back to the loudness of that take. Quieter takes stay quieter, and the
noise comes down with them. A clip is turned down only if it would clip.

Negative examples stay synthetic: “hey peter”, “hey people”, “hello piko”,
and the other near misses in `hey_piko.toml`.

## Match the robot’s feature hop

openWakeWord’s batch embedding does not match the streaming listener on the
robot. The trainer walks audio in the same 512-sample blocks the robot uses,
with the same 1280-sample hop, and pads a little silence so the last phrase
is flushed. The exported classifier sees 16 frames of 96-dimensional
embeddings, the same shape the robot scores.

The loss is class-balanced. Positives and negatives each contribute half, so
a huge negative batch cannot hide a missed wake, and the printed loss falls
when either class gets better.

## What the run looked like

The full recipe is 25,000 positive windows, 25,000 negative windows, and
50,000 steps. The exported model is an average of the stronger checkpoints,
not whichever step happened to be last.

On the held-out mix, the best-ranked checkpoint was step 15,000: accuracy
about 0.94, recall about 0.89, and about 0.75 false accepts per hour on the
public openWakeWord validation features. The last step was a bit more
conservative on false accepts and a bit lower on recall. The number that
mattered was on the robot: saying “Hey Piko” in the room wakes it.

## Try it

1. Clone the trainer, install it, and download the pinned assets.
2. Put the openWakeWord v0.5.1 mel and embedding models in `assets/frontend/`.
3. Record your phrase on the robot mic and save more than eight clips as
   16 kHz mono WAV files in `real/clips/`.
4. Edit `hey_piko.toml` if the phrase is not “Hey Piko”.
5. `uv run python -m wakeword generate` and then `train`.
6. Install `runs/hey_piko/bundle/` with Piko’s wake setup, and launch with
   `--wake-engine openwakeword`.
7. Confirm the phrase with motion off (`--still`). Then clear the space
   around the head and run with `--wobble` so the antennas and head move
   with the conversation.

Your recordings, feature files, and weights stay local unless you choose to
publish them. The AudioSet, LibriTTS, and room-impulse assets keep their own
licenses.
