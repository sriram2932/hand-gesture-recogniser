# Hand Gesture Recogniser

I kept seeing this project in reels. Someone holds both hands up to their webcam, coloured skeletons appear over their fingers, and a little label next to each hand names the gesture. Peace sign on the left, rock on on the right. It looks like magic until you break it into pieces, and then it is a very buildable weekend project. So I built it.

Point your webcam at your hands and the app draws a green skeleton over your left hand and a purple one over your right, puts a bounding box around each, and labels what you are doing. It recognises six gestures: peace sign, rock on, open palm, pointing, fist and call me. Anything else shows as Unknown rather than guessing.

One honest note up front. I did not train a vision model for this. Google's MediaPipe Hands does the hard part, which is finding 21 landmarks on each hand in every frame. My part is everything after that: working out which fingers are extended, mapping that pattern to a gesture, smoothing the label so it does not flicker, and drawing the skeleton, box and text. That split is exactly why the classifier can be tested properly without a camera.

## How the classification works

MediaPipe returns 21 landmarks per hand, in normalised coordinates where y grows downwards. For the index, middle, ring and pinky fingers, a finger counts as extended when its tip sits above its PIP joint on screen. The thumb extends sideways instead of up, so it gets its own check: with the palm facing the camera, a right hand has its thumb on the left of the image, so an extended thumb tip sits further left than its IP joint. A left hand is the mirror image, and the check flips with the handedness label.

That gives five booleans per hand. The gesture is just a lookup on the pattern:

| Gesture | Thumb | Index | Middle | Ring | Pinky |
|---|---|---|---|---|---|
| Peace sign | down | up | up | down | down |
| Rock on | down | up | down | down | up |
| Open palm | up | up | up | up | up |
| Pointing | down | up | down | down | down |
| Fist | down | down | down | down | down |
| Call me | up | down | down | down | up |

Any other pattern is Unknown. I would rather show Unknown than confidently name a gesture you are not making.

Raw labels wobble for a frame or two while a hand moves between poses, so each hand gets a majority-vote smoother over the last five frames. A single odd frame cannot change the label, but a deliberate new pose takes over within a few frames.

## Run it

Live mode needs a webcam plus OpenCV and MediaPipe:

```bash
pip install -r requirements.txt
python -m hand_gesture_recogniser
```

Press `s` to save a screenshot and `q` to quit. The frame is mirrored, so moving your hand left moves it left on screen, and an FPS counter sits in the corner. If your camera is not device 0, pass `--camera 1`. The smoothing window is adjustable too, for example `--window 7` for steadier labels.

No camera handy, or you just want to see the classifier work? The demo mode needs neither OpenCV nor MediaPipe. It feeds synthetic landmark sets, made-up coordinates with each finger clearly up or down, through the same classifier the live app uses:

```bash
python -m hand_gesture_recogniser --demo
```

Real output from running it:

```text
Hand gesture recogniser demo
Synthetic landmarks only. No camera, no MediaPipe.

Hand   Expected     Classified   Fingers up
-------------------------------------------
Left   Peace sign   Peace sign   index, middle
Right  Peace sign   Peace sign   index, middle
Left   Rock on      Rock on      index, pinky
Right  Rock on      Rock on      index, pinky
Left   Open palm    Open palm    thumb, index, middle, ring, pinky
Right  Open palm    Open palm    thumb, index, middle, ring, pinky
Left   Pointing     Pointing     index
Right  Pointing     Pointing     index
Left   Fist         Fist         none
Right  Fist         Fist         none
Left   Call me      Call me      thumb, pinky
Right  Call me      Call me      thumb, pinky

12 of 12 synthetic cases classified as expected.
```

That output is also saved in `examples/demo-output.txt`. To be clear about what it proves: the synthetic hands are coordinates I typed in, so 12 of 12 shows the pattern logic and the left and right thumb handling are correct. It says nothing about accuracy on a real camera feed, which depends on lighting, distance and how cleanly MediaPipe tracks your hands.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

There are 66 tests and none of them need a camera, OpenCV or MediaPipe. They cover every gesture on both hands, the thumb check flipping with handedness, unknown patterns, the smoother ignoring a one-frame flicker but following a real pose change, bounding box maths including clamping at the frame edges, and the demo output itself.

## Project structure

```text
hand_gesture_recogniser/
    gestures.py    finger states and gesture classification, pure Python
    smoothing.py   majority-vote label smoother, one per hand
    synthetic.py   made-up landmark sets for the demo and tests
    drawing.py     skeleton, bounding box and label drawing
    app.py         webcam loop and the no-camera demo
tests/             pytest suite, no camera needed
examples/          saved demo output
scripts/demo.py    run the demo without installing anything
```

The core modules never import OpenCV or MediaPipe at the top level. Only the live loop and the drawing function touch them, and both fail with a clear message if the libraries are missing.

## Honest limits

- This is a rule-based classifier, not machine learning. It knows six exact finger patterns and nothing else. A thumbs up, for example, is Unknown here, because thumb-only is not in the table.
- The finger checks assume your palm roughly faces the camera and your fingers point roughly up. Turn your hand sideways or point your fingers at the camera and the up and down logic stops meaning much.
- The thumb check is a heuristic based on sideways position. It works for open palm and call me, but a thumb tucked loosely across the palm can occasionally read as extended.
- MediaPipe tracking quality sets the ceiling. Poor lighting, hands too close to the lens, fast movement and one hand hiding the other all produce noisy landmarks, and noisy landmarks produce wrong labels. The smoother hides brief glitches, not sustained ones.
- Handedness comes from MediaPipe on the mirrored frame. If it swaps left and right, the colours and labels swap with it.

## Ideas to extend it

- Add more patterns to the table. Thumbs up and OK sign are the obvious next two, though OK needs a fingertip distance check, not just up and down.
- Use gestures as controls: open palm to pause, fist to mute, pointing to move a cursor. That is where this stops being a demo and starts being an interface.
- Record landmark sequences and train a small classifier on them, then compare it honestly against the rule-based version on held-out data.
- Add a Tamil sign language mode. I teach Tamil and build Tamil language tools, so a small set of Tamil fingerspelling gestures would be a natural next step for me.

## Licence

MIT. See `LICENSE`.
