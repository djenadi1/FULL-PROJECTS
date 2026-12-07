# Alpine snow depth estimation

I rendered snowy alpine scenes in Unreal Engine 5, where every pixel's depth is exact, and trained a small model that corrects Depth Anything 3's depth with LiDAR. Then I used it to fly a simulated drone across a 3.6 km valley with no terrain map.

![Drone flight with the camera, model depth, LiDAR and map panels](images/drone/flight_view.jpg)

| | Result |
|---|---|
| Drone, long route at 15 m/s | Reached the goal, 13.5 m off, never closer than 11.9 m to the ground |
| Validation renders, AbsRel | 0.977 with DA3 alone, 0.387 with my model (v5) |
| Real mountain photos, AbsRel | 0.962 with DA3 alone, 0.854 with v5 |
| Real roads with real LiDAR | DA3 with a simple scale fix still beats v5 |

The drone flies in a simulator with clean LiDAR, so it doesn't show the model could fly a real one. The [drone section](#drone-demo) lists its limits.

**Status:** the dataset is rendered and the current model is v5. From 10 to 100 m, DA3 alone is still better on renders. Motion is switched off, and the test split hasn't been used.

**Dataset:** [Ab1231/alpine-snow-depth](https://huggingface.co/datasets/Ab1231/alpine-snow-depth) on Hugging Face

**Drone demo:** [40 s video with sound](videos/drone_showcase.mp4)

## Folder layout

| Folder | What's in it |
|---|---|
| `notebooks/` | The model and training notebook, the sensor simulators, and the DA3 saving and scoring scripts |
| `data/` | Where the [dataset](https://huggingface.co/datasets/Ab1231/alpine-snow-depth) goes, not stored in git |
| `DA3_OUT/` | Saved DA3 depth, not stored in git |
| `models/` | The trained v5 weights, [`refiner_v5.pt`](models/refiner_v5.pt) (44 MB, MIT licence). Older weights aren't stored in git |
| `images/` | Figures for this README: `renders/`, `real/` and `drone/` |
| `videos/` | The drone video |

Depth models have very little to work with in snow and flat light, and real depth labels are hard to get because LiDAR picks up snowflakes. I rendered alpine snow scenes in Unreal Engine 5, where the depth is exact, and my plan is to train a small model on them that corrects the depth from a frozen Depth Anything 3.

## The plan

| Part | What it is |
|---|---|
| Dataset (done) | 1,556 images in 778 pairs on real terrain around the Eiger, in sun, flat light and snowfall. Each has exact depth and pose. |
| Sensor simulators (done) | Python scripts that turn exact depth into LiDAR and exact poses into noisy GPS/IMU. The snow noise is measured from 30 real Boreas scans in heavy snow, so it's only a first calibration. |
| Refiner | CNN encoder, transformer bottleneck with a residual skip, and CNN decoder. Takes DA3Metric-Large depth, LiDAR and RGB, then outputs corrected depth and a confidence map. The warped previous depth is switched off for now, because it hurt close range. |
| Evaluation | Tests on held-out renders and on real snow driving scenes from DENSE and Boreas. |

LiDAR is randomly switched off during training, so the model can run without it.

## Depth Anything 3 on the renders

I ran frozen DA3Metric-Large on the 1,426 train and validation frames and left the test split unscored. These are plain averages over frames, with sky left out.

| Group | AbsRel | Order | Spread | Overlap |
|---|---:|---:|---:|---:|
| Overall | 0.962 | 0.951 | 0.402 | 0.518 |
| Sun | 0.961 | 0.979 | 0.487 | 0.587 |
| Flat light | 0.962 | 0.946 | 0.392 | 0.512 |
| Snowfall | 0.963 | 0.918 | 0.291 | 0.425 |
| High views | 0.999 | 0.933 | 0.401 | 0.550 |
| Ground views | 0.906 | 0.979 | 0.404 | 0.471 |
| Perfect score | 0 | 1 | 1 | 1 |

AbsRel scores real distance. Order is the Spearman correlation with the exact depth, so it shows whether DA3 knows what's near and far. Spread is the ratio of the two standard deviations of log depth, and overlap compares their histograms after removing the overall scale.

DA3 gets the order right but the metres wrong: the median pixel reads about 0.001 of its true distance, and even within 100 m it reads 0.177 of it. Spread also drops from 0.487 in sun to 0.291 in snowfall, so snow flattens its depth. A single scale correction won't fix that, which leaves the refiner real work to do.

## Current model: v5

After the first model failed on real images, I audited the data and rebuilt how the model uses LiDAR. These are the changes:

- It sets one scale for the whole frame, then makes a capped correction per pixel, up to about 20x either way.
- It removes lone LiDAR points first. In a test on simulated snowfall this kept 96.9% of real points and 0.9% of flake points.
- It spreads each remaining point to nearby pixels, and gets told directly how wrong DA3 is there.
- Right next to a LiDAR point, the output uses that point's value, and the network takes over further away.
- The loss adds real AbsRel and counts each distance band equally.
- Training uses fresh LiDAR noise every epoch, flips and colour changes.
- A residual skip goes around the transformer.
- Motion is off, because the warp made close range worse.

I also fixed the simulator, which was dropping too many points on shallow slopes. It's still sparser than the real sensor: my best frames reach about 21,000 points, against about 42,000 in a real road frame.

All setups below are scored on the same frames, on pixels without a LiDAR point. "Scale fix" rescales DA3 with the median LiDAR ratio, and only runs where at least 50 points survive the filter.

| AbsRel | DA3 | DA3 + scale fix | First model | v4, no skip | v5 |
|---|---:|---:|---:|---:|---:|
| Validation renders, 180 frames | 0.977 | 0.696 (60 frames) | 0.540 | 0.378 | 0.387 |
| Real mountains, 120 photos | 0.962 | 0.644 (57 photos) | 1.242 | 0.824 | 0.854 |
| Real clear road, 12 frames | 0.152 | 0.147 | 18.059 | 0.514 | 0.469 |
| Real snow road, 24 frames | 1.281 | 1.235 | 55.352 | 7.655 | 5.936 |

| Validation renders, AbsRel by distance | DA3 | First model | v5 |
|---|---:|---:|---:|
| 0 to 10 m | 0.619 | 3.757 | 0.343 |
| 10 to 30 m | 0.782 | 3.932 | 1.651 |
| 30 to 100 m | 0.894 | 3.597 | 2.114 |
| 100 to 300 m | 0.961 | 0.841 | 0.453 |
| 300 m to 1 km | 0.989 | 0.593 | 0.382 |
| 1 to 3 km | 0.996 | 0.323 | 0.350 |
| Over 3 km | 0.998 | 0.313 | 0.331 |

v5 is my pick over v4 because it's better on the real roads and on most real mountain scores, including log error (0.963 against 1.110) and pixels within 25% (0.222 against 0.197), though the gaps are small and these are few frames. Its simulated LiDAR scores flatter it: the points come from the same depth used for scoring, and the output is pinned to them. That makes the real road rows, with real LiDAR, the fairest test of LiDAR, and there the simple scale fix still wins clearly. Close range is better but not solved, because 10 to 100 m is still worse than DA3.

The notebook has the v5 model and a 26-epoch training run from scratch. v5's real weights came in stages (15 epochs with motion, a few without, then 8 on the current setup), so a run from scratch hasn't been tested in full and may score differently.

## Drone demo

[Watch the video](videos/drone_showcase.mp4) (40 s, 2K, with sound, sped up 12x). The sound is synthesised from the flight data, it wasn't recorded.

![Drone flight with the camera, model depth, LiDAR and map panels](images/drone/flight_view.jpg)

To see if the v5 depth is usable for anything, I flew a simulated drone across a valley in Unreal Engine 5 with no terrain map. It starts by climbing 10 m, then every 5 seconds it does this:

1. Renders a 720p view and simulates LiDAR for it.
2. Runs DA3 and v5 to get depth.
3. Puts that depth on a top-down height map with 5 m cells, using a GPS position with 1.5 m of noise.
4. Plans a new route with A*, where climbing costs 12 times as much as flying flat, so going round beats going over.

It also holds at least 10 m above the ground it believes is on its route, until GPS says it has reached the goal. The planner only gets the model depth, GPS, the goal's position and a height cap taken from the two end points. The exact terrain is only used to report clearance and detect crashes.

I tried three speeds on a shorter route of 1,506 m in a straight line, one flight each:

| Speed | Reached goal | Lowest clearance | Time under 10 m | Distance flown |
|---:|---|---:|---:|---:|
| 10 m/s | Yes | 11.8 m | 0 s | 5,733 m |
| 15 m/s | Yes | 11.9 m | 0 s | 3,271 m |
| 20 m/s | Yes | 5.8 m | 0.5 s | 5,747 m |

Then I flew the longer route at 15 m/s, which is the flight in the video:

| Long route | |
|---|---:|
| Straight line | 3,567 m, climbing about 295 m |
| Flown | 5,311 m in 417 s, with 84 inferences |
| Best low route, using the exact terrain | About 4,682 m |
| Highest point above the start | 44 m |
| Lowest clearance | 11.9 m |
| Mean AbsRel, overall and under 100 m | 0.293 and 0.193 |
| Final distance from the goal | 13.5 m |

![The flown route on the exact terrain, from green to blue](images/drone/route.jpg)

It went round the high ground and stayed low, which is what I wanted, but this is a simulator demo and doesn't show it could fly for real:

- The LiDAR comes from the exact render depth, so it's much cleaner than a real sensor, and the close-range safety depends on it.
- Heading is exact, and the planner gets the true altitude. There's no wind or IMU drift.
- It's one flight per setup, and the wandering looks partly random: the 10 and 20 m/s flights went back and forth for about 2.5 km more than the 15 m/s flight. So 15 m/s being best may be partly luck.
- I chose the end points knowing a low route existed between them.
- Its map is rough. On an earlier flight the typical height error was 55 m, which probably makes it turn away from walls that aren't there.
- The frames are real-time renders, while the model trained on path traced ones.

The mapping and search idea comes from [MonoNav](https://arxiv.org/abs/2311.14100) (Simon and Majumdar, 2023), and A* is from Hart, Nilsson and Raphael (1968). I wrote my own version of both for this.

## Areas of improvement

- **Close range.** In v5 on renders, 10 to 30 m scores 1.651 and 30 to 100 m scores 2.114, both worse than DA3's 0.782 and 0.894. The next step I'd try is a separate near path led by LiDAR, with its own loss, and a learned switch to the current model for far range.
- **Real LiDAR and snow.** On real snow roads v5 scores 5.936, and 40.8 under 10 m, against DA3's 1.281. Those scores include flakes in the LiDAR used for scoring, so they're shaky, but it's far from working.
- **Simulator density.** My best simulated frames get about half the points of a real road frame, and the published dataset still has LiDAR from the older simulator.
- **More data.** 1,246 frames from one 90 km area is small for 11 million parameters, and if augmentation doesn't help, more renders are the next step.
- **Motion.** It's off in v5, so whether motion helps is still untested there. The warp code is right: with exact depth and motion its median error is 0.045%. The trouble was its input. DA3 can put the ground only a few metres away, so a real move can carry those points past the camera, and only 32% of the picture was covered, with 45% of warped pixels on sky. Warping the first model's predictions with sky removed still made 0 to 10 m worse, 5.04 against 1.78 with motion off, so it needs more work.
- **Sensor marks in the output.** LiDAR scan lines and warp grid patterns show up in the refiner's depth and in its error map, so it's copying the sensor pattern where it should be smoothing between points.
- **Flat light and snowfall.** Flat light has the worst AbsRel and snowfall the worst δ1 and order, which is the condition this project is about.
- **Confidence map.** On the first model, its rank correlation with real error is only 0.135, and about 0 on high views, so it can't yet be trusted to flag bad pixels. I haven't measured this on v5.
- **LiDAR realism.** The snow noise comes from 30 scans of one heavy snowfall from a car, so it needs testing against real LiDAR, and lighter snow isn't measured.
- **Real images.** The model trains only on renders of mountains, and real images score much lower than renders: 22% of pixels within 25% on real mountains against 40% on renders. It needs near-ground renders and some real training images.
- **A proper real test.** The real-image tests are small quick checks. The full GeoPose3K archive, with a snow subset, could be the real alpine test I dropped, and DENSE and Boreas still need setting up as planned.
- **A fairer baseline.** DA3's scale is so wrong that fixing scale alone would beat it by a wide margin. It should also be compared with DA3 after one scale correction per frame.

## Things I decided

- **Depth Anything 3 stays frozen.** The repo only documents inference, and at 0.35 billion parameters it probably won't fit fine-tuning on my RTX 3080. I use DA3Metric-Large because that checkpoint is Apache 2.0.
- **No real alpine test set.** Going to mountain sites with the right equipment costs more than I can cover as one person without funding, so I use public real data instead. This means the results won't prove anything about real alpine photos.
- **The generator stays private.** The dataset is public under MIT, with the swisstopo and Copernicus credits kept, but the generator code isn't in this repo, and neither is the drone flight code.

## Credits

Written by Mohammed Djenadi. The Unreal Engine 5 data generator was written with AI help (Claude): I planned it, guided the work and debugged it. The depth model, training, evaluation and drone flight are my own code.

## Earlier results with the first model

Everything in this section is the first model, not v5. I kept it because it shows how I got to v5, and because v5 hasn't been run on all of these tests yet.

<details>
<summary>First refiner results, what it sees, and its tests on real images</summary>

### First refiner results

These come from 12 epochs on 1,246 training frames, with an RTX 3080 at batch size 2. The last 6 epochs added real AbsRel to the loss, because the first loss alone left overshoot on nearby pixels. Scores are on the 180 validation frames, so they're slightly optimistic. I chose the loss with them, and the test split hasn't been used.

| Score | DA3 alone | Refiner | Perfect |
|---|---:|---:|---:|
| AbsRel | 0.977 | 0.562 | 0 |
| Log error | 6.022 | 0.460 | 0 |
| δ1, pixels within 25% | 0.002 | 0.341 | 1 |
| Near and far order | 0.954 | 0.940 | 1 |
| Typical distance vs true | 0.001x | 0.941x | 1x |

The refiner beats DA3's mean AbsRel on 168 of 180 frames. Near and far order is the one score where DA3 stays ahead. These numbers are better than DA3's, but they're still weak for a depth model: only about a third of pixels are within 25% of the true distance.

| Group | Frames | AbsRel | δ1 | Order |
|---|---:|---:|---:|---:|
| Sun | 78 | 0.441 | 0.395 | 0.961 |
| Flat light | 58 | 0.753 | 0.330 | 0.932 |
| Snowfall | 44 | 0.525 | 0.261 | 0.913 |
| High views | 92 | 0.355 | 0.355 | 0.919 |
| Ground views | 88 | 0.779 | 0.327 | 0.961 |

I also tested the same weights with sensors switched off. LiDAR here is simulated, so its gain only holds in simulation.

| Sensors | AbsRel | Log error | δ1 |
|---|---:|---:|---:|
| All | 0.562 | 0.460 | 0.341 |
| No motion | 0.590 | 0.459 | 0.339 |
| No LiDAR | 1.097 | 0.501 | 0.328 |
| RGB only | 1.225 | 0.504 | 0.318 |

### What the model sees

These are four validation frames I picked by hand. The first three have unusually strong LiDAR, up to 20,667 points, because the ground is close, while most frames have far fewer and about half have none. In each figure, the top row is the input (camera, simulated LiDAR, DA3 depth and the warped previous depth) and the bottom row is the output next to the exact depth, then the error and the model's uncertainty. Refiner and exact depth share a colour scale, with red near and blue far.

The LiDAR dots are enlarged so they're visible. The ones scattered across the mountains in the snowfall frame are simulated flake returns.

Sun, AbsRel 0.21:

![Inputs and outputs in sun](images/renders/sun_0204_b.jpg)

Flat light, AbsRel 0.73, with the scan lines visibly printed into the refiner's depth:

![Inputs and outputs in flat light](images/renders/flatlight_0099_b.jpg)

Snowfall, AbsRel 0.41:

![Inputs and outputs in snowfall](images/renders/snowfall_0159_b.jpg)

Flat light with weak LiDAR, AbsRel 0.32, where most of the warp is empty:

![Inputs and outputs in flat light with weak LiDAR](images/renders/flatlight_0003_b.jpg)

### Tests on real images

These tests used the first model, and v5's scores on the same images are in the section on it above. Everything above is on renders, so I also tried the same weights on real photos. These are quick checks: neither is the full planned evaluation, and the refiner never saw any of these images.

**Keep this in mind when reading these results.** I trained the model only on rendered, snow-covered mountains, because I couldn't get real snowy mountain images with exact depth and camera details myself. The real test images don't match that: most of the mountain photos have little snow, and the road scenes aren't mountains at all. So these numbers are only an approximation of how it would do on real snowy mountains, and they aren't a direct test of that. A proper test needs real snowy mountain photos with known depth, and I've only checked the first 120 photos of GeoPose3K so far.

#### Real mountains

I took the first 120 photos from the [GeoPose3K](https://cphoto.fit.vutbr.cz/geoPose3K/) archive (about 3,000 photos of real mountains). Their depth comes from terrain models and known camera poses, and the median terrain distance is 1,662 m. "Perfect scale" rescales DA3 with the true depth, which no real system could do, so it only shows how much of DA3's error is scale.

| Score | DA3 alone | Refiner, RGB only | DA3, perfect scale |
|---|---:|---:|---:|
| Typical distance vs true | 0.03x | 0.98x | 1.00x |
| Log error | 4.482 | 1.195 | 0.626 |
| δ1, pixels within 25% | 0.002 | 0.109 | 0.446 |
| Near and far order | 0.905 | 0.876 | 0.905 |
| AbsRel, mean of photos | 0.961 | 1.311 | 1.894 |
| AbsRel, median photo | 0.978 | 0.804 | 0.558 |

| True distance | DA3 AbsRel | Refiner AbsRel |
|---|---:|---:|
| Under 100 m | 0.848 | 3.761 |
| 100 m to 1 km | 0.944 | 1.624 |
| 1 to 3 km | 0.982 | 0.910 |
| 3 to 10 km | 0.991 | 0.692 |
| Over 10 km | 0.997 | 0.750 |

The refiner carries over to real mountains in one way: it gets the overall scale about right where DA3 reads about 30 times too near, and it beats DA3's AbsRel on 88 of 120 photos. It's still weak, though. Only 11% of pixels are within 25%, against 34% on renders, and its order is a little worse than DA3's. Close range is what pushes its mean AbsRel above DA3's. DA3 with a correct scale is far better than the refiner on log error and δ1, so one real distance measurement might be worth more than this model.

**LiDAR isn't used in these mountain results.** These photos have no real LiDAR, so the refiner runs on RGB and DA3 alone, without the sensor meant to set its close-range scale. On renders, removing LiDAR nearly doubles AbsRel, from 0.562 to 1.097, so this is a harder setup than the model was built for. Adding simulated LiDAR to these photos helped only a little (mean AbsRel 1.237, and 3.134 under 100 m), but that isn't a fair test of real LiDAR: the points come from the same terrain depth used for scoring, and half the photos get none because the terrain is out of range.

There are limits to this test. These 120 aren't a random sample, and few have much snow: 99 photos have under 10% white terrain, so this says little about snow. Trees and buildings aren't in the terrain models, and small alignment errors affect ridgelines.

In the figure below, I chose the rows by score from the 16 openly licensed photos with some snow: a better one, the median and a worse one. DA3 has its own colour scale, because its values are so small. On these three the refiner scores 0.85, 1.39 and 2.80, against DA3's 1.00, 0.96 and 0.91, so this group is harder for it than the full set.

![Real mountain photos with terrain depth, DA3 and refiner](images/real/real_mountains.jpg)

Photos: Computer Vision and Geometry Group, ETH Zurich, via GeoPose3K (Brejcha and Čadík, 2017), Creative Commons Attribution-ShareAlike. This figure is shared under the same licence.

#### Real roads

I tested 36 frames from [Boreas](https://registry.opendata.aws/boreas/) (CC BY 4.0), held back 20% of each frame's real LiDAR as the score and gave the rest to the model. None of these scans were used to calibrate the simulator.

| Setup | Clear road AbsRel, 12 frames | Clear road δ1 | Snow road AbsRel, 24 frames | Snow road δ1 |
|---|---:|---:|---:|---:|
| DA3 alone | 0.152 | 0.832 | 1.282 | 0.651 |
| DA3 + one scale fix from LiDAR | 0.147 | 0.844 | 1.197 | 0.692 |
| Refiner, RGB only | 31.870 | 0.003 | 78.526 | 0.001 |
| Refiner + real LiDAR | 18.135 | 0.002 | 55.301 | 0.002 |

This is a clear failure. On a real road, DA3's scale is already about right, and the refiner still pushes depth 15 to 29 times too far, even with real LiDAR as input. On my renders DA3 reads about 1,000 times too near, so I think the refiner learned to push everything far. Don't use this model near the ground, on a robot for example. DA3 with a scale fix from a real sensor is a much better start there.

The snow numbers are shaky. Order is only about 0.36 for every setup, which suggests snowflakes are polluting the LiDAR used as the score. Two of these drives also share a snowfall with the calibration scans.

![Clear road with real LiDAR, DA3 and refiner](images/real/real_test_clear.jpg)

![Snow road with real LiDAR, DA3 and refiner](images/real/real_test_snow.jpg)

Road images and LiDAR: [Boreas](https://registry.opendata.aws/boreas/) (Burnett et al., 2023), CC BY 4.0.

</details>
