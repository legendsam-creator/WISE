"""Small, dependency-free primitive ontology shared by symbolic and learned paths."""

PRIMITIVES: dict[str, tuple[str, ...]] = {
    "attr:blue": ("blue", "azure", "cobalt", "cerulean"),
    "attr:red": ("red", "crimson", "scarlet", "ruby"),
    "attr:green": ("green", "emerald", "verdant", "jade"),
    "attr:silver": ("silver", "chrome", "metallic", "steelgrey"),
    "type:stone": ("stone", "rock", "boulder", "pebble"),
    "type:tree": ("tree", "oak", "sapling", "cedar"),
    "type:device": ("device", "machine", "gadget", "instrument"),
    "type:guardian": ("guardian", "protector", "sentinel", "keeper"),
    "type:tower": ("tower", "spire", "beacon", "turret"),
    "type:vehicle": ("vehicle", "car", "truck", "wagon"),
    "rel:connected_to": ("connected", "linked", "joined", "touching"),
    "rel:protected_by": ("protected", "guarded", "shielded", "defended"),
    "rel:adjacent_to": ("adjacent", "beside", "neighboring", "near"),
    "rel:above": ("above", "over", "higher"),
    "rel:contains": ("contains", "holds", "houses"),
    "rel:supports": ("supports", "bears", "carries"),
}

OTHER_WORDS = tuple(
    "the a an of to by with that are is which and how many count find list show identify "
    "exists exist there be all both every objects things items whose having from for "
    "please return give me are those these then do does has have in on under around if "
    "number total calculate result what are there whose relation relationship between "
    "can could should that those whose that satisfy satisfying matching named called "
    "conditions condition each any whether check".split()
)

LABELS = tuple(PRIMITIVES) + ("OTHER",)
