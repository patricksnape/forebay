import forebay

ds = forebay.Dataset("data/imb")      # `objects` holds several tags per image: its class, maybe `ball`, for dogs maybe `bone`
TAGS = ("cat", "dog", "fox", "owl", "ball", "bone")


def tag_uses(label, **plan):
    pipe = forebay.Pipeline(forebay.Plan(ds, batch=40, seed=0, **plan)).image(size=16)
    v = pipe.plan_view(steps=pipe.steps_per_epoch(), columns=["objects"])
    names = v.names["objects"]                     # tags come as comma-joined codes; names[code] is the tag
    objs = [[names[int(c)] for c in o.split(",")] for o, e in zip(v.samples["objects"], v.samples["epoch"]) if e == 0]
    print(f"{label:37}{len(objs):4d} uses  " + "  ".join(f"{t} {sum(t in o for o in objs):3d}" for t in TAGS))


tag_uses("as stored")
tag_uses("Balance('objects')", weights=forebay.Balance("objects"))
tag_uses("Balance('objects', multi=Multi.SUM)", weights=forebay.Balance("objects", multi=forebay.Multi.SUM))
tag_uses("RepeatFactor('objects', 0.2)", weights=forebay.RepeatFactor("objects", thresh=0.2))
tag_uses("where=\"'ball' in objects\"", where="'ball' in objects")
