"""Word lists used by the extractor. Data only, no logic."""


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


def _table(text: str) -> dict[str, str]:
    """Parse lines of `canonical: alias, alias` into an alias -> canonical mapping."""
    found: dict[str, str] = {}
    for line in text.strip().splitlines():
        canonical, _, aliases = line.partition(":")
        found[canonical.strip()] = canonical.strip()
        for alias in aliases.split(","):
            if alias.strip():
                found[alias.strip()] = canonical.strip()
    return found


NUMBER_WORDS = {
    **{
        word: n
        for n, word in enumerate(
            "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
            "fifteen sixteen seventeen eighteen nineteen twenty".split()
        )
    },
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
    "hundred": 100,
    "dozen": 12,
}

MONTHS = {
    name: n
    for n, names in enumerate(
        (
            "jan january", "feb february", "mar march", "apr april", "may", "jun june",
            "jul july", "aug august", "sep sept september", "oct october", "nov november",
            "dec december",
        ),
        start=1,
    )
    for name in names.split()
}  # fmt: skip

WEEKDAYS = {
    name: n
    for n, names in enumerate(
        (
            "monday mon", "tuesday tue tues", "wednesday wed", "thursday thu thur thurs",
            "friday fri", "saturday sat", "sunday sun",
        )
    )
    for name in names.split()
}  # fmt: skip

# unit -> (kind, factor to the base unit of that kind)
UNITS: dict[str, tuple[str, float]] = {}
for _kind, _spec in {
    "duration": """
        1e-9 ns nanosecond nanoseconds
        1e-6 us µs μs microsecond microseconds
        1e-3 ms msec msecs millisecond milliseconds
        1 s sec secs second seconds
        60 min mins minute minutes
        3600 h hr hrs hour hours
        86400 d day days night nights
        604800 wk wks week weeks
        2629800 month months
        31557600 yr yrs year years""",
    "size": """
        1 byte bytes
        1e3 kb kilobyte kilobytes
        1e6 mb megabyte megabytes
        1e9 gb gigabyte gigabytes
        1e12 tb terabyte terabytes
        1024 kib ki
        1048576 mib mi
        1073741824 gib gi
        1099511627776 tib ti""",
    "weight": """
        1e-3 mg milligram milligrams
        1 g gr gram grams
        1e3 kg kgs kilo kilos kilogram kilograms
        28.3495 oz ounce ounces
        453.592 lb lbs pound pounds""",
    "volume": """
        1 ml milliliter milliliters millilitre millilitres
        10 cl
        100 dl
        1e3 l liter liters litre litres
        4.92892 tsp teaspoon teaspoons
        14.7868 tbsp tablespoon tablespoons
        236.588 cup cups
        3785.41 gallon gallons""",
    "length": """
        1e-3 mm
        1e-2 cm
        1 m meter meters metre metres
        1e3 km kilometer kilometers kilometre kilometres
        0.0254 inch inches
        0.3048 ft foot feet
        0.9144 yd yard yards
        1609.344 mile miles""",
    "area": """
        1 m² sqm square_meter square_meters square_metre square_metres
        1e4 ha hectare hectares
        1e6 km² square_kilometer square_kilometers square_kilometre square_kilometres
        0.092903 sq_ft sqft ft² square_foot square_feet
        4046.86 acre acres
        2.58999e6 square_mile square_miles""",
    "frequency": "1 hz\n1e3 khz\n1e6 mhz\n1e9 ghz",
    "power": "1 w watt watts\n1e3 kw kilowatt kilowatts",
    "speed": "1 km/h kmh kph\n1.609344 mph",
    "bitrate": "1e3 kbps\n1e6 mbps mbit/s\n1e9 gbps gbit/s",
    "energy": "1 kcal calorie calories cal",
    "pixels": "1 px pixel pixels",
}.items():
    for _line in _spec.strip().splitlines():
        _factor, *_names = _line.split()
        for _name in _names:
            UNITS[_name.replace("_", " ")] = (_kind, float(_factor))

CURRENCIES = {
    "$": "usd", "usd": "usd", "dollar": "usd", "dollars": "usd", "bucks": "usd",
    "€": "eur", "eur": "eur", "euro": "eur", "euros": "eur",
    "£": "gbp", "gbp": "gbp", "quid": "gbp",
    "₺": "try", "tl": "try", "try": "try", "lira": "try",
    "¥": "jpy", "yen": "jpy", "jpy": "jpy",
    "chf": "chf", "cad": "cad", "aud": "aud", "inr": "inr", "₹": "inr", "rupees": "inr",
}  # fmt: skip

# Products and other names where two members of one family exclude each other in the same role.
FAMILIES: dict[str, dict[str, str]] = {
    "database": _table("""
        postgres: postgresql, psql, pg, postgre
        mysql:
        mariadb:
        sqlite: sqlite3
        mongodb: mongo
        cockroachdb: cockroach
        dynamodb: dynamo
        cassandra:
        clickhouse:
        duckdb:
        firestore:
        mssql: sql server, ms sql, microsoft sql server
        oracle db: oracle database"""),
    "broker": _table("""
        rabbitmq: rabbit mq
        kafka: apache kafka
        sqs: amazon sqs
        nats:
        mosquitto:"""),
    "cache": _table("redis:\nmemcached: memcache\nvalkey:"),
    "language": _table("""
        python: python3, cpython
        javascript: js, ecmascript
        typescript: ts
        java:
        kotlin:
        golang: go
        rust:
        ruby:
        php:
        c#: csharp, c sharp
        c++: cpp
        swift:
        scala:
        elixir:
        haskell:
        perl:
        dart:"""),
    "distribution": _table("""
        ubuntu:
        debian:
        fedora:
        arch: arch linux
        centos:
        alpine: alpine linux
        rhel: red hat
        opensuse: suse
        nixos:"""),
    "cloud": _table("""
        aws: amazon web services
        gcp: google cloud, google cloud platform
        azure: microsoft azure
        hetzner:
        digitalocean: digital ocean
        heroku:
        vercel:
        netlify:
        fly.io:
        render.com:"""),
    "backend framework": _table("""
        django:
        flask:
        fastapi: fast api
        express: express.js, expressjs
        rails: ruby on rails
        laravel:
        spring boot: spring
        nestjs: nest.js
        asp.net: asp.net core"""),
    "frontend framework": _table("""
        react: react.js, reactjs
        vue: vue.js, vuejs
        angular: angularjs
        svelte: sveltekit
        solidjs: solid.js"""),
    "editor": _table("""
        vscode: vs code, visual studio code
        neovim: nvim
        vim:
        emacs:
        intellij: intellij idea
        pycharm:
        sublime text: sublime"""),
    "node package manager": _table("npm:\nyarn:\npnpm:"),
    "container runtime": _table("docker:\npodman:"),
    "orchestrator": _table("kubernetes: k8s\nnomad:\ndocker swarm: swarm"),
    "web server": _table("nginx:\napache: httpd, apache httpd\ncaddy:\ntraefik:\nhaproxy:"),
    "test runner": _table("""
        vitest:
        jest:
        mocha:
        jasmine:
        pytest: py.test
        unittest:
        junit:
        rspec:"""),
    "git host": _table("github:\ngitlab:\nbitbucket:"),
    "operating system": _table("windows: windows 10, windows 11\nmacos: mac os, os x, osx\nlinux:"),
    "color": _table("""
        red:
        blue: navy
        green:
        yellow:
        orange:
        purple: violet
        pink:
        black:
        white:
        grey: gray
        brown:
        beige:"""),
    "diet": _table("vegan:\nvegetarian: veggie\npescatarian:"),
}  # fmt: skip

# Everyday words too: only names when capitalized or used like "written in go".
AMBIGUOUS_NAMES = _words(
    "go rust ruby swift dart java scala c# express spring rails react angular vue solid arch "
    "alpine oracle flask swarm apache caddy render sublime windows ts js pg kafka nats perl"
)
PREDICATE_ONLY_FAMILIES = frozenset({"color", "diet"})

# Opposite states. (group, truth)
# On/off states that can be looked up. Rules ("allowed", "required") are left out on purpose:
# "this is not allowed" is no mistake of the model just because the user says it is.
STATES: dict[str, tuple[str, bool]] = {}
for _group, _yes, _no in (
    ("enabled", "enabled active activated on", "disabled inactive deactivated off"),
    ("public", "public", "private"),
    ("open", "open", "closed shut"),
    ("encrypted", "encrypted", "unencrypted plaintext"),
    ("online", "online up reachable", "offline down unreachable"),
    ("supported", "supported", "unsupported"),
    ("available", "available", "unavailable"),
    ("included", "included", "excluded"),
    ("synchronous", "synchronous sync", "asynchronous async"),
    ("mutable", "mutable writable", "immutable read-only readonly"),
    ("stateful", "stateful", "stateless"),
    ("refundable", "refundable", "non-refundable nonrefundable"),
    ("locked", "locked", "unlocked"),
    ("free", "free", "paid"),
):
    STATES.update(dict.fromkeys(_yes.split(), (_group, True)))
    STATES.update(dict.fromkeys(_no.split(), (_group, False)))

DETERMINERS = _words(
    "a an the this that these those my our your his her its their all both each every any some "
    "another such"
)
PRONOUNS = _words("it they them he she this that these those i we you one there here everything")

# Words that never tell two things apart.
NEUTRAL = _words(
    "current actual existing own exact correct right main primary overall total final whole entire "
    "new given specific particular respective said same set configured setting value parameter "
    "option property field number amount level info information detail details configuration "
    "config default-value called named"
)
# Words for "the thing we are talking about"; "the server" may well be "the API server".
GENERIC = _words(
    "api server app application service backend site website project system program script tool "
    "instance process container host component module machine web daemon proxy node user"
)

ALIASES = {
    "db": "database", "databases": "database", "env": "environment", "envs": "environment",
    "repo": "repository", "app": "application", "apps": "application", "srv": "server",
    "svc": "service", "k8s": "kubernetes", "auth": "authentication", "pwd": "password",
    "pass": "password", "passwd": "password", "usr": "user", "username": "user",
    "cost": "price", "fee": "price", "fare": "price", "rent": "price", "due": "deadline",
    "guest": "people", "person": "people", "attendee": "people", "participant": "people",
    "folk": "people", "headcount": "people", "adult": "people",
    "kid": "child", "children": "child", "colour": "color", "ram": "memory", "mem": "memory",
    "conn": "connection", "max": "maximum", "min": "minimum", "maxim": "maximum",
    "highest": "maximum", "lowest": "minimum", "largest": "maximum", "ver": "version",
    "loc": "location", "place": "location", "expiration": "expiry", "expire": "expiry",
    "departure": "depart", "leave": "depart", "arrival": "arrive", "landing": "arrive",
    "launch": "launch", "golive": "launch", "start": "start", "begin": "start",
    "beginning": "start", "commence": "start", "kickoff": "start",
    "finish": "end", "ending": "end", "conclude": "end",
    "length": "duration", "last": "duration", "take": "duration", "time-out": "timeout",
    "retry": "retry", "retries": "retry", "wifi": "wifi", "wi-fi": "wifi", "directory": "folder",
    "dir": "folder", "path": "location", "stored": "location", "boss": "manager",
    "row": "line", "rows": "line", "record": "line", "records": "line",
    "replicas": "replica", "workers": "worker", "listen": "port",
}  # fmt: skip

ENVIRONMENTS = {
    "production": "production", "prod": "production", "live": "production",
    "staging": "staging", "stage": "staging", "stg": "staging",
    "development": "development", "dev": "development", "local": "development",
    "localhost": "development", "test": "test", "testing": "test", "qa": "test", "ci": "test",
}  # fmt: skip
# Words that only say what a product of this family is used for: "unit tests run on Jest".
FAMILY_WORDS = {
    "test runner": _words("test tests testing unit component integration suite spec"),
    "database": _words("data storage persistence store backend"),
    "cache": _words("caching store"),
    "web server": _words("reverse proxy front frontend http"),
    "package manager": _words("package packages dependency dependencies install"),
}

# Qualifiers that make a different fact out of the same noun phrase.
CONTRASTS = _words(
    "default maximum minimum average previous old former original next first second third fourth "
    "last left right upper lower north south east west internal external inner outer inbound "
    "outbound read write weekday weekend monthly yearly annual daily weekly hourly upstream "
    "downstream secondary legacy alternative optional recommended typical estimated remaining"
)

# Nouns that take a single name or word: "the branch is main", "project lead: Ada".
NAME_NOUNS = _words(
    "name owner lead manager maintainer contact author publisher branch region zone city town "
    "country venue hotel restaurant airline airport carrier destination origin title plan tier "
    "theme color brand model make gate seat room terminal platform track bucket license licence "
    "format encoding protocol status mode type role language currency framework library engine "
    "driver strategy algorithm method user database table schema host hostname domain teacher "
    "doctor supervisor captain winner champion capital birthplace hometown nationality genre "
    "breed species dialect timezone locale charset provider vendor supplier registry topic queue "
    "namespace cluster profile environment material fabric flavor flavour side size grade major "
    "subject course department company employer sponsor client customer partner"
)

LISTENING = _words(
    "listens listen listening runs run running bound binds bind exposed exposes served serves "
    "serving serve available reachable accessible hosted hosts mapped forwarded deployed lives "
    "sits starts started starting published sitting answers responds up"
)
# Verbs that name an attribute by themselves: "it times out after 30 seconds".
VERB_ATTRIBUTES = {
    "takes": "duration", "take": "duration", "took": "duration", "lasts": "duration",
    "last": "duration", "waits": "wait", "wait": "wait", "expires": "expiry", "expire": "expiry",
    "costs": "price", "cost": "price", "priced": "price", "weighs": "weight", "weigh": "weight",
    "starts": "start", "start": "start", "started": "start", "begins": "start", "begin": "start",
    "launches": "launch", "launch": "launch", "launched": "launch", "opens": "open",
    "closes": "close", "ends": "end", "end": "end", "ended": "end", "finishes": "end",
    "leaves": "depart", "leave": "depart", "departs": "depart", "depart": "depart",
    "arrives": "arrive", "arrive": "arrive", "lands": "arrive", "boards": "boarding",
    "ships": "ship", "ship": "ship", "shipped": "ship", "released": "version",
    "retries": "retry", "retry": "retry", "measures": "size", "retained": "retention",
    "kept": "retention", "refreshes": "refresh", "rotates": "rotation", "born": "birth",
    "founded": "founding", "built": "construction", "published": "publication",
    "delivered": "delivery", "delivers": "delivery",
}  # fmt: skip
HAVING = _words(
    "has have had uses use using used needs need requires require includes include contains "
    "contain allows allow supports support accepts accept holds hold seats provides offers comes "
    "runs run running keeps keep sends send makes make gets get got serves serve feeds fits "
    "handles handle processes stores creates create expects expect invited inviting booked "
    "hosting ordered bought buying own owns fetches fetch returns return"
)
PARTICIPLES = _words(
    "set configured fixed limited capped scheduled planned due located based stored saved kept "
    "called named written built made coded implemented developed hosted deployed assigned "
    "allocated expected supposed going rated priced listed defined pinned installed targeted "
    "targeting developing locked bumped moved changed updated upgraded raised lowered increased "
    "reduced decreased switched migrated pushed postponed extended shortened"
)
CHANGED = _words(
    "bumped moved changed updated upgraded raised lowered increased reduced decreased switched "
    "migrated pushed postponed extended shortened set adjusted modified replaced renamed "
    "configured fixed edited rescheduled"
)
DIRECTIVES = _words(
    "set change update switch move bump raise lower increase decrease reduce make rename migrate "
    "use keep upgrade downgrade adjust configure modify extend shorten postpone push reschedule "
    "put turn go replace convert"
)
SWITCHES = {"enable": True, "activate": True, "disable": False, "deactivate": False}

BE = _words("is are was were be been being 's 're 'm am remains remain stays stay becomes became")
MODALS_FIRM = _words("will shall must needs need has have should")
MODALS_SOFT = _words("could would might may can")
ADVERBS = _words(
    "now currently still already actually just only also definitely certainly always usually "
    "typically generally normally exactly precisely really indeed obviously clearly simply "
    "officially finally then again today instead even both probably likely possibly presumably "
    "apparently basically essentially strictly initially originally permanently temporarily "
    "automatically tomorrow tonight yesterday daily weekly"
)
APPROXIMATELY = _words("about around approximately approx roughly ~ circa almost nearly ish")
BOUNDS = _words("least most over under above below than exceeding beyond")
PREPOSITIONS = _words(
    "on at in to by from with under via through into per within near between of for as until "
    "till since after before during off onto against without"
)
NEGATIONS = _words("not n't no never cannot without neither nor")
BREAKS = _words(
    "and but or so because since while whereas although though which who whom whose where when "
    "that if unless then until whenever once whether however therefore thus plus"
)

QUESTION_WORDS = _words(
    "who what where when why how which can could would should will shall do does did is are was "
    "were have has had may might am"
)
TENTATIVE = (
    "maybe", "perhaps", "possibly", "probably", "i think", "i believe", "i guess", "i suspect",
    "i assume", "i'd guess", "not sure", "no idea", "might be", "may be", "could be", "seems to",
    "appears to", "presumably", "if i remember", "iirc", "afaik", "likely",
)  # fmt: skip
HYPOTHETICAL = (
    "for example", "for instance", "e.g.", "let's say", "lets say", "suppose", "imagine",
    "hypothetically", "assuming", "what if", "in case", "as an example", "such as",
    "would be", "could", "might", "i recommend", "i suggest", "i'd recommend", "i'd suggest",
    "you may want", "you might want", "consider ", "feel free", "if you", "if your", "if we",
    "if the", "if it", "unless", "once you", "once the", "would", "should you", "alternatively",
    "try ",
)  # fmt: skip
OTHERS = ("many people", "most people", "some people", "other people")
# The speaker takes an earlier statement back.
RETRACTIONS = (
    "i was wrong", "was incorrect", "was wrong", "is incorrect", "is wrong", "were wrong",
    "my mistake", "i misspoke", "i made a mistake", "i mistakenly", "i incorrectly", "apologize",
    "apologies", "i previously said", "i earlier said", "i said earlier", "i stated earlier",
    "not correct", "mistaken", "i misread", "i confused", "i mixed up", "contrary to",
)  # fmt: skip
PAST = _words("previously formerly originally")
