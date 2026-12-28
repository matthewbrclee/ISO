# ISO shot finder

ISO turns high school and AAU game film into a shooting report for one player. The report side works. **Finding the shots automatically does not work well enough yet, and that is the problem to solve.**

## The task

**Input:** one continuous clip from a single sideline camera that pans, tilts and zooms, plus the athlete's jersey number and jersey color.

**Output:** a CSV with one row per field-goal attempt.

| Column | Meaning |
|---|---|
| `time_s` | Video time of the shot, in seconds |
| `made` | 1 or 0 |
| `shooter` | Jersey number, blank if unknown |

Work on it in this order:

1. Find every shot.
2. Call make or miss.
3. Say whether the shooter was our athlete.
4. Later: shot location, open or contested, catch-and-shoot or off the dribble.

Suggested target before customers rely on it: at least 95% of shots found on several full games, with few false alarms. A tool that only suggests shot times for a person to confirm would already be useful at a lower score.

You don't have to keep any of the existing code or approach.

## Where it stands

All runs are on the same 5-minute clip (Gretna vs Hastings), scored on 11 hand-checked shots: 3 makes and 8 misses.

| Version | Shots found | Make/miss right | False shots | Scoreboard reader |
|---|---|---|---|---|
| v4.6 | 8 of 11 | 7 of 8 | 1 | On |
| v4.7 | 7 of 11 | 6 of 7 | 0 | Off |
| v4.9 | 6 of 11 | 4 of 6 | 0 | Off |
| v4.10 | 3 of 11 | 2 of 3 | 6 | On |
| v4.11 | Not run on real film | | | |

How to read this:

- It is one clip and 11 shots, so small differences mean little. The court and rim points were also clicked again between some runs, which changes the result.
- v4.10 had a bug that treated every rim as the left basket. v4.11 fixes it. That does not explain every miss: v4.9 did not have the bug and still missed 5 shots.
- The synthetic test passes 6 of 6 shots, but it has not predicted real performance. Trust real film only.

## How it works now

| Step | What it does |
|---|---|
| 1. Load the film | One continuous sideline video, 5 minutes at a time |
| 2. Mark the court | A person clicks court lines, rims, the score and the game clock. A fixed-position camera model (pan, tilt, zoom) is fitted to the clicks |
| 3. Track everything | YOLO with BoT-SORT follows the players, and a second YOLO model finds the ball, on every third frame |
| 4. Sort the teams | Splits players by jersey color and drops refs, coaches and the bench |
| 5. Identify players | Joins broken-up tracks using jersey numbers (EasyOCR) and appearance (DINOv2) |
| 6. Find the shots | Drops balls that aren't moving, fits arcs that end near a rim (RANSAC), then calls make or miss and picks the shooter |
| 7. Check the scoreboard | Score went up means a make. Clock stopped means the shot doesn't count |
| 8. Pick our athlete | Finds him by jersey number and team |
| 9. Measure each shot | Location, distance, nearest defender, and catch-and-shoot or off the dribble |
| 10. Review | A person checks the shots it wasn't sure about |
| 11. Make the report | PDF with percentages, a shot chart and a shot list |

**Most help needed:** step 6, then step 5.

## What goes wrong

- **The ball is often not seen in flight.** In the v4.9 run, 6,672 of 7,812 ball detections were dropped as stationary, and accepted flights had only 5 to 13 sightings. Some real flights may be lost in that filter; nobody has checked.
- **Player IDs fragment.** Five minutes gave about 190 track IDs for one team and 170 for the other. After joining, there were still about 55 per team, and there should be about 10.
- **Teammates look alike to the appearance model.** Typical DINOv2 similarity between two different teammates was 0.85.
- **Errors stack.** If the shooter is wrong, then zone, defender distance and shot type are wrong too.
- **Too much setup.** Each new game needs clicks, then a long GPU run.

## Suggestions

These are ideas, not tested results.

- **Try skipping full player tracking for step 1.** Crop around each rim and train a small video classifier for shot, make and miss.
- **Use the scoreboard as an anchor.** When it was readable it caught the makes, and it only needs one box per game. Not all film has a score graphic.
- **Find the shooter last.** Look only at the seconds before each detected shot, and only answer "our athlete or not".
- **Find the court automatically** with a keypoint model, to remove the clicking.
- **Get more labeled games early.** Eleven shots is far too few to tune on. Hold some games out for testing.

## What's in this folder

| Path | What it is |
|---|---|
| `Basketball_Film_Analyzer_v4.11.ipynb` | The full notebook, made for Colab with a GPU |
| `steps/` | The 20 main notebook cells as separate files, for reading. They share globals and don't run alone |
| `benchmark/` | The answer key, a baseline result and the scoring script |
| `source/` | Scripts that generate the notebook, plus the synthetic test |
| `film/` | Empty. Matthew sends the clip separately |

Score your own results:

```
python benchmark/grade.py my_shots.csv
```

`python benchmark/grade.py benchmark/baseline_v4.9.csv` reproduces the v4.9 row above. The `shooter` column in the answer key is still blank and needs filling in.

To rebuild the notebook or run the synthetic test:

```
pip install ultralytics lap scikit-learn opencv-python scipy pandas matplotlib ipython
cd source
python build_nb3.py ../rebuilt.ipynb
VARY=1 SCORE7=1 python test_synthetic.py
```

The code grew through many quick versions. Expect long cells, global variables and patches applied to strings. Read `steps/`, not `source/`, to understand it.

## Before using this commercially

- **Ultralytics YOLO is AGPL-3.0.** Ultralytics says commercial use needs either open-sourcing the whole project or a paid Enterprise license, and that this includes models trained with it. ISO charges for reports, so settle this early or pick a detector with a permissive license. See https://www.ultralytics.com/license
- **SportsMOT is CC BY-NC**, so it can't be used to train a commercial model.
- **Most players on film are minors.** Keep film and player crops private, don't post them or put them in a public repo, and only train on film we have permission to keep.

## Needed from Matthew

- [ ] The 5-minute Gretna clip
- [ ] `iso_ball.pt` from Google Drive, in the ISO folder (the trained ball model, if there is one)
- [ ] The `ISO/ball_dataset` folder from Google Drive (labeled ball pictures)
- [ ] Shooter numbers for the 11 shots in the answer key
- [ ] Two or three more full games with permission to use them
