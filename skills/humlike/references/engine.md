# The engine: every setting

Most pictures need none of this: `humlike.py draw 'WORDS'` writes `character.py` for you, repairs the pose (`auto.json`) and frames it. Use the keys below in `fix`, for example `humlike.py fix "pose.armR.hand='point' camera.focal=4800"`, or edit `character.py` and run `humlike.py all`. The full run log is `log.txt`; read it only when a run stops.

One job is one folder with a `character.py` that defines `CHARACTER = dict(...)`. Write only what differs from the defaults in `scripts/cfg.py`. An unknown top-level key stops with a message.

Colours are linear light, 0 to 1, not sRGB. Dark cloth is about .05, mid skin .4/.25/.17, light skin .6/.4/.3, deep skin .18/.09/.055, white cloth .5.

## Person

| Key | Values |
|---|---|
| `sex` | `'male'`, `'female'` |
| `age` | 0 young adult to 1 elderly. There are no children |
| `build` | `slim athletic heroic stocky heavy` |
| `height_cm` | real height |
| `girths` | override any measure in cm: `'wrist girth' 'upper arm girth' 'forearm girth' 'neck girth' 'chest girth' 'waist girth' 'hip girth' 'thigh girth' 'calf girth' 'hand length' 'upper arm length' 'forearm length' 'hip breadth' 'waist breadth' 'crotch height' 'shin length'` |
| `muscle` | 0 to 1, how deeply muscle is cut. Default comes from build and age |
| `bust` | women: 0 flat, .5 medium, 1 full. Default comes from build |
| `blend` | bone structure mix, `dict(african=,asian=,caucasian=)`, adding to 1. Skin colour is separate, in the palette |
| `face` | `strong lean soft round`, or a dict of face controls with `base=` |
| `expression` | `fierce determined calm smile smirk sad surprised` |
| `iris`, `brow`, `lashes` | eye colour, strengths |
| `hair` | `style` windswept short crew long curly afro tied swept (combed back off the brow, long and streaming) bald; `length`, `color`, `wind=(x,y,z)`, `forelocks`, `strands` |
| `beard` | `style` none stubble short full long; `color` |

## Pose

`pose='seated_throne'`, or change parts: `pose=dict(base='contrapposto', neck=(10,0,5), armR=dict(...))`.

+x is the viewer's right, which is the character's LEFT. y is up, +z is toward the viewer. One unit is height/19.69. An ankle at y=-7.38 is a foot on the ground.

| Key | Meaning |
|---|---|
| `weight` | `'L'`, `'R'` or `'both'`: which leg carries. Hip height is then worked out |
| `root` | pelvis (turn, side tilt, lean) in degrees. Side tilt: + lifts the character's left hip. Lean: + forward, - rolled back for sitting |
| `spine` | chest against pelvis: (side bend, turn, lean) |
| `neck` | head against chest: (turn, side tilt, nod) |
| `shift` | slides the pelvis |
| `legR`, `legL` | `ank=(x,y,z)`, `yaw` = where knee and foot point, optional `pitch` for a lifted heel, `air=True` for a foot off the ground |
| `armR`, `armL` | `up`, `fo`, `hd` directions for upper arm, forearm, hand; `pn` where the palm faces; `hand` = claw open relaxed rest fist point staff |
| arm by target | `at=(x,y,z)` for the wrist, or `at=('thigh','L',t,out,up)` to rest on a thigh, t from hip 0 to knee 1; `el` = which way the elbow points |
| `seat` | `dict(kind='block' 'throne' 'stool' 'rock' 'none', height=share of stature)`. Its presence makes the figure sit |

## Dress, place, light

`costume=dict(...)`: `top` none open_vest closed_vest tshirt long_sleeve; `tucked`; `legs` fitted loose shorts; `footwear` boots shoes barefoot; `belt`; `scarf`; `headband`; `wraps` '', 'R', 'L', 'RL'; `gloves`; `cape` True or `dict(length=.8, margin=.5)`, margin keeps it clear of armour; `robe` True or `dict(length=.86, open=26)` (standing only); `hat` 'wide' or 'pointed'; `staff` True or 'plain'.

`ground` rock flat none. `palette`: skin top trim trousers belt scarf staff wraps band metal footwear rock lips gloves cape robe hat.

`light=dict(key=, key_power=, rim=, rim_power=, exposure=)`. `background=dict(sky=[5 colours top to horizon], glow=, glow_at=(x,y), glow_power=, city=, lightning=None 'hand' 'staff', seed=)`.

`camera=dict(W=,H=,eye=,at=,focal=)`. Low `eye` y makes a figure imposing. A seated figure gets its own closer, turned camera unless you set one.

## Anything else: extras.py

Armour, horns, wings, swords, bags: put an `extras.py` beside `character.py`. It runs inside the scene step. Declare new materials in `character.py`:
`extras={'gold':dict(color=(.55,.36,.10),finish='metal')}` with finish cloth, leather or metal. For plate armour use `polish=.85` (it then mirrors sky and ground) and `trim=('gold',.062)` for a contrasting rim.

A full worked suit is in `examples/knight.py`, `knight_extras.py` and `knight_relief.py` (copy them as `character.py`, `extras.py`, `relief.py`). Set `UPS=True` in the extras when the sword is held high. `relief.py` is optional and runs in the light step: it engraves lines, rays and hammer marks that stay sharp at any size.

Ready to use there:

- `tubeM(points, radius, EX['gold'], flat=1.)`: rods, horns, straps, blades (`flat` below 1)
- `slab(centre, half_sizes, edge_radius, EX['gold'], tag, yaw)`: blocks
- `add(points, quads, EX['gold'])` and `grid(nu, nv, wrap)`: any surface
- `shell(keep, offset, smooth, fold, EX['gold'], tag)`: a fitted layer over the body wherever `keep` is above 0. `x, y, z` are each skin point on the reference body, `armW['L']` its arm weight, `nb` the number of points. Good for breastplates, greaves, shoulder plates
- `drape(ytop, ybot, EX['gold'], tag, verts, centre)`: hanging cloth
- `ps.P['wrist.R']`, `ps.G['wrist.R']`: where a joint is, and its rotation. Main joints: root spine05 to spine01 neck01 head upperarm01 lowerarm01 wrist upperleg01 lowerleg01 foot, with .L or .R

Landmarks on the reference body, by y: knee -2.3, crotch 1.1, hip joint 1.9, belt 3.4, navel 3.8, under the chest 6.3, collarbone 7.7, chin 9.1, eyes 10.6, crown 11.5.

```python
# shoulder plates and a short sword at the belt
for sd,k in (('L',1),('R',-1)):
    shell(np.where((armW[sd]>.25)&(x*k>0), np.minimum(y-7.0, 1.0-np.abs(Sa-.35)), -1.), .20, 8, np.zeros(nb), EX['gold'], 60)
hip=ps.P['upperleg01.L']+np.array([1.0,1.4,.2]); tubeM([hip+np.array([.10*t,-.9*t,-.25*t]) for t in np.linspace(-.6,4.5,20)], np.interp(np.linspace(0,1,20),[0,.12,.13,.16,.17,1],[.09,.09,.42,.42,.16,.04]), EX['gold'], flat=.4)
```

## Styles

`style='oil'` is the default. `style=dict(name='comic',title='NAME',tag='A line')` finishes in another style; see `styles.md`.

## Commands and times

`setup` once per machine or session (packages plus about 60 MB of CC0 body data from GitHub). Then `new`, `body`, `check`, `scene`, `light`, `colour`, `paint`, or `all`. Add `--draft` for half size or `--scale .7` for anything between. Full size (3000 by 4200) needs about 11 GB of memory, half size about 3; run full-size jobs one at a time. On four cores a body takes 1 to 3 minutes, a check about 10 seconds, a scene under a minute, and a full-size painting several minutes. `body` is skipped when nothing about the body changed.

## Limits

- Adults only, always clothed in finished pictures.
- Robes and long skirts hang only from standing figures.
- Two people touching, animals, vehicles and detailed interiors are not built in. Make each figure in its own job and compose.
- Faces are convincing at poster size, not portraits. Do not aim for the likeness of a real person.
