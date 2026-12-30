# Body parts: what is right, what goes wrong, what to change

Checked part by part against free, famous pictures: the "We Can Do It!" and "I Want You" posters, a 1940s comic cover, Michelangelo's hand of Adam, Dürer's praying hands and the Greek Spear Bearer. The engine holds these numbers by itself; use the table to judge, to correct with `fix`, or to draw by hand.

| Part | Right | Usual fault | Change |
|---|---|---|---|
| Eyes | each 19 to 20% of the face wide, one eye apart, iris 43% of the opening and tucked under the upper lid, one small spark | too small, all iris, no white; or white all round, which looks startled | `face.eyes/l-eye-scale-incr=.3` (and `r-`) |
| Lids | dark thick upper line on the lid's edge, crease above, faint lower line only at the outside, soft shadow on the white | a dark band painted across the eyeball | `lashes=1.4` |
| Brows | solid, dark, thick by the nose, thin at the tail | pale and feathery | `brow=1.2` |
| Nose | base a third of the way up from chin to hairline; two dark nostrils, one side in shade | no nostrils, so no nose | `face.nose/nose-scale-vert-incr=.3` |
| Mouth | upper lip dark, lower lip light with a highlight, shadow beneath; as wide as the inner edges of the irises | one flat tone | `palette.lips=(.5,.1,.08)` |
| Head | 7.5 heads tall, 8 for a hero; eyes at half height; width .66 to .70 of height | women's skulls too wide | `face.head/head-oval=.5` |
| Ear | from eye level to nose base, bare skin | hair colour spilling over it | |
| Hair | a mass with depth, soft uneven hairline, never a hole or a ruled edge | comb-like roots, shaved temples | `hair.length=1.2` |
| Beard | fills under the lower lip, stops at the lip and before the ear | bare patch, teeth-like gaps | `beard.style='short'` |
| Hand | chin to hairline long | | `girths.'hand length'=19` |
| Resting hand | fingers curl more and more from first to little; the first is nearly straight | all folded at the knuckles like a hook | `left hand relaxed` |
| Fist | fingers shut first, thumb lying across the first two | thumb standing out to the side | `right fist` |
| Pointing | first finger straight, the rest a fist | | `right hand pointing` |
| Shoulders | two head-widths across for a hero, 1.6 for a woman | round hills | `girths.'chest girth'=100` |
| Chest, men | a flat fan, thickest low and outside. Lower edge almost level, 4 cm under the nipple, in line with the end of the breastbone; it turns a corner and climbs to the armpit. Nipples .23 of the chest girth apart | edge too high, scar-like lines, two round cushions | `muscle=.8` |
| Chest, women | two soft drops on a round ribcage, turned outward, not two balls facing front. Straight slope above, full curve below (45 to 55). Points .19 of the chest girth apart, .725 of height up in a bra, a little lower with age | spread wide, low and shapeless, which reads as sagging; or balloons | `small bust`, `full bust`, `bust=.5` |
| Shirt over the chest | cloth hangs from the highest point and spans the gap between the breasts; it never cups each one or dips under it. Light on the slope above, shade on the slope below | painted-on cloth; arches (^) across the belly, which read as flab | |
| Folds of a top | only where cloth is pulled or gathered: out of the armpit, falling from the chest, standing on the belt, one slack sweep across the waist, lowest in the middle | even ripples everywhere | |
| Waist and hips | hip to waist breadth: men 1.05 to 1.15, women 1.2 to 1.35 | flared or pinched | `girths.'hip breadth'=33` |
| Thigh | starts at the groin, level with the pubic bone; heroic man 57 to 62 cm round | grows out of the belt, balloon | `girths.'thigh girth'=56` |
| Knee | .288 of height up; square cap; thigh and shin about equal | too high, which makes a long shin and a short thigh | |
| Calf | highest on the outside, full at a third down | a pillar | `girths.'calf girth'=37` |
| Foot | .152 of height long; ankle higher inside than outside | floating | `ground='flat'` |
| Dark skin | warm light, soft edge light | ashy grey edges | `light.rim_power=.8` |

Order when something looks wrong: measure it, find the first stage where the number is off, change it there, then look at the same part on another body. Hips and legs come first; `hips-and-lower-body.md` goes deeper, `posing.md` covers balance, `anatomy.md` all sizes, `cloth-hair-paint.md` finishing, `mistakes.md` past faults.

By hand, without the engine: feet, pelvis, thighs, ribcage, head, arms, in that order. Fill the figure with black; if the pose still reads, add clothes, then light from one side, then the face, and only then small accents.
