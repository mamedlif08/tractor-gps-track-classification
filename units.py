"""
Parse unit_name into plate + model and decide what kind of machine it is.

unit_name looks like "00-XX-000  JD 9970": plate first, then the model
(sometimes with double spaces, typos and different spelling of the same brand).

machine_type:
    tractor    - field tractors (MTZ/Belarus, John Deere, New Holland, Fendt, Landini, Lovol)
    harvester  - cotton pickers, combines, windrowers, self-propelled sprayers
    excluded   - cars, vans, trucks, buses, forklifts, excavators, loaders
    unknown    - nothing matched; check by hand and add a rule
"""
import re

# Order matters: the first matching rule wins.
RULES = [
    # --- excluded first, so "Cat 428F2 Backhoe Loader" or "Hyundai 25DT-7" never become tractors
    ("excluded", r"\b(lada|niva|polo|wolswagen|volkswagen|tucson|accent|hyndai|staria|corolla|rav4|hilux|"
                 r"mercedes|isuzu|qazel|gazel|transit|doblo|rosa|l200|jac)\b"),
    ("excluded", r"jungh|junghe|\bdfg\d|\d+\s*d[t]?-?\d|35d-7|ekskavator|excavator|backhoe|loader|"
                 r"\bcat\b|jinggong|jcb|faresin"),
    # --- harvesters / self-propelled field machines
    ("harvester", r"\bjd\s*(9970|cp\s*690|w\s*230)\b|\bnh\s*tc\b|\btc\s*\d|\bhars\b|horsch|leeb"),
    # --- tractors
    ("tractor", r"\bmtz\b|belarus|\bjd\b|john\s*deere|\bnh\b|new\s*holland|fendt|landini|lovol|loval"),
]
_COMPILED = [(t, re.compile(p, re.IGNORECASE)) for t, p in RULES]


def split_unit_name(unit_name: str) -> tuple[str, str]:
    """'00-XX-000  JD 9970' -> ('00-XX-000', 'JD 9970')"""
    if not unit_name:
        return "", ""
    parts = re.sub(r"\s+", " ", unit_name.strip()).split(" ", 1)
    plate = parts[0]
    model = parts[1] if len(parts) > 1 else ""
    return plate, model


def machine_type(model: str) -> str:
    for t, rx in _COMPILED:
        if rx.search(model or ""):
            return t
    return "unknown"


if __name__ == "__main__":
    import sys
    for line in sys.stdin:
        name = line.strip()
        if name:
            print(f"{machine_type(name):10s} {name}")