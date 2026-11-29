# Person dataset annotation quality checklist

Use this on every batch before training.

- [ ] Only authorised, consented test-scene images are included.
- [ ] Every visible person is labelled, including people in the background if they are visibly identifiable as people in the frame.
- [ ] Each person has one tight bounding box covering the visible person extent according to the team's consistent annotation rule.
- [ ] The class ID is always `0` (`person`).
- [ ] Boxes are not duplicated and do not accidentally include nearby objects.
- [ ] Images with no people have an empty `.txt` file (not a missing label file).
- [ ] Blurry/unusable images are removed or documented; do not silently keep bad labels.
- [ ] Train, validation and test were separated by recording session/location before frame selection/annotation.
- [ ] No same-session bursts or near-identical frames cross between splits.
- [ ] Test labels are locked and are not used to choose thresholds or training epochs.
- [ ] At least two people review a sample of annotations and resolve disagreements.

## Recommended first practical collection target

A useful first campus pilot is around 400–600 still images, for example 60% train, 20% validation and 20% test, with splits separated by recording session/location rather than random image shuffling. Include varied distances, single/multiple people, partial occlusion, indoor/outdoor lighting, backlighting, and a meaningful portion of empty-scene negatives (roughly 15–25%). These counts are a starting target, not a guarantee of a particular accuracy score. More varied independent scenes generally help more than many near-identical frames.

## Do not claim

- One confidence value is not accuracy.
- A saved person sighting is not a missing-person match.
- A higher precision number is not useful if recall collapses; report both.
- A model's test score only describes the specific held-out dataset and conditions used.
