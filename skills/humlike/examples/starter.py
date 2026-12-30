# Write only what differs from the defaults. Every key is explained in references/engine.md
CHARACTER=dict(
 name='New character',
 sex='female',             # 'male' or 'female'
 age=.15,                  # 0 young adult ... 1 elderly. Adults only
 build='athletic',         # slim, athletic, heroic, stocky, heavy
 height_cm=170,
 expression='calm',        # fierce, determined, calm, smile, smirk, sad, surprised
 face='soft',              # strong, lean, soft, round
 pose='contrapposto',      # standing: hero_rock contrapposto hands_on_hips power_wide stride presenting | seated: seated_upright seated_throne seated_lean
 costume=dict(top='long_sleeve',legs='fitted',footwear='boots',belt=True),
 hair=dict(style='curly',color=(.05,.03,.02)),      # windswept short crew long curly afro tied bald
 ground='rock',            # rock, flat, none
 palette=dict(skin=(.42,.26,.18),top=(.10,.06,.12),trousers=(.06,.06,.07)))
