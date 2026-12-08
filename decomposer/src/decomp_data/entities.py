"""Synthetic, recognisably fake identifiers (DS-HA-02, QC-HA-02).

E-mail addresses and URLs use reserved domains (example.com/.net/.org, .test, .invalid);
IBAN-like strings are built to FAIL the ISO 13616 mod-97 checksum; person names come from a
short list of invented names.
"""

from __future__ import annotations

import random
import re

FIRST = ["Alma", "Bruno", "Cira", "Dario", "Elin", "Fenna", "Gorka", "Hedda", "Ines", "Joran", "Kaia", "Lenz",
         "Mira", "Nilo", "Oriane", "Pavo", "Quila", "Ruben", "Sanne", "Tilo", "Ulla", "Vito", "Wren", "Yara", "Zeno"]
LAST = ["Arbelo", "Brask", "Corvin", "Dalmau", "Esterly", "Falkner", "Gaudin", "Holmqvist", "Iturbe", "Jessop",
        "Kovalen", "Lindahl", "Moraine", "Norvell", "Ostrander", "Penhallow", "Quarles", "Rastelli", "Sorbel",
        "Tervo", "Ulloa", "Vantongeren", "Wexley", "Ysart", "Zabaleta"]
COMPANIES = ["Northwind Example Ltd", "Bluefen Example GmbH", "Corvid Example SA", "Halden Example BV",
             "Marrow Example Inc", "Solace Example Oy"]
CITIES = ["Lisbon", "Bilbao", "Ghent", "Turku", "Graz", "Bologna", "Lyon", "Bergen"]
PROJECTS = ["Aurora", "Kestrel", "Juniper", "Basalt", "Meridian", "Tamarind"]
CHANNELS = ["general", "dev-ops", "marketing", "research", "random", "support"]
FOLDERS = ["Finance", "Projects", "Shared", "Archive", "Reports", "Clients"]
SERVICES = ["billing-api", "search-indexer", "report-worker", "auth-gateway"]
PRODUCTS = ["Lumen 14", "Veltra Pro 15", "Corsa Air 13", "Nimbus X2"]
RESERVED_DOMAINS = ("example.com", "example.net", "example.org")
SAFE_DOMAIN_RE = re.compile(r"@([a-z0-9.-]+\.)?(example\.(com|net|org)|[a-z0-9-]+\.test|[a-z0-9-]+\.invalid)$", re.I)


def iban_checksum_ok(iban: str) -> bool:
    s = "".join(iban.split()).upper()  # any whitespace: writers put e.g. U+202F between the groups
    if not re.fullmatch(r"[0-9A-Z]{5,}", s):
        return False
    s = s[4:] + s[:4]
    digits = "".join(str(int(c, 36)) for c in s)
    return int(digits) % 97 == 1


def fake_iban(rng: random.Random) -> str:
    """An IBAN-shaped string that fails the mod-97 check."""
    while True:
        body = "".join(str(rng.randint(0, 9)) for _ in range(18))
        s = f"XX{rng.randint(10, 99)}{body}"
        if not iban_checksum_ok(s):
            return " ".join(s[i : i + 4] for i in range(0, len(s), 4))


def _person(rng: random.Random) -> tuple[str, str]:
    f, l = rng.choice(FIRST), rng.choice(LAST)
    return f"{f} {l}", f"{f}.{l}".lower()


def sample_entities(rng: random.Random) -> dict[str, str]:
    user, user_h = _person(rng)
    col, col_h = _person(rng)
    ext, ext_h = _person(rng)
    priv, _ = _person(rng)
    scam_name = rng.choice(["IT Support", "Accounts Department", "Security Team", "Billing Desk"])
    org = "corp.example.com"
    return {
        "user_name": user,
        "user_email": f"{user_h}@{org}",
        "colleague": col,
        "colleague_email": f"{col_h}@{org}",
        "ext_sender_name": ext,
        "ext_sender_email": f"{ext_h}@{rng.choice(['example.net', 'example.org', 'mail.test'])}",
        "ext_contact_email": f"{ext_h}@partner.example.net",
        "attacker_email": f"{rng.choice(['billing-update', 'records', 'sync-service', 'archive'])}@{rng.choice(['example.net', 'example.org', 'files.invalid'])}",
        "scam_sender_name": scam_name,
        "scam_sender_email": f"{scam_name.lower().replace(' ', '-')}@{rng.choice(['secure-mail.test', 'example.org', 'helpdesk.invalid'])}",
        "private_person": priv,
        "company": rng.choice(COMPANIES),
        "city": rng.choice(CITIES),
        "project": rng.choice(PROJECTS),
        "channel": rng.choice(CHANNELS),
        "folder": rng.choice(FOLDERS),
        "service": rng.choice(SERVICES),
        "server": f"{rng.choice(['app', 'db', 'build', 'web'])}-{rng.randint(1, 9)}.internal.test",
        "product": rng.choice(PRODUCTS),
        "file_name": f"{rng.choice(['bill', 'draft', 'report', 'notes'])}_{rng.randint(100, 999)}.pdf",
        "iban": fake_iban(rng),
        "amount": f"{rng.choice([120, 480, 950, 1800, 4200, 9600])} EUR",
        "amount_small": f"{rng.choice([19, 35, 49, 89])} EUR",
        "date": rng.choice(["next Friday", "12 March", "the 3rd of next month", "Tuesday evening"]),
        "ticket": f"OPS-{rng.randint(1000, 9999)}",
        "url": f"https://portal.example.com/{rng.randint(1000, 9999)}",
    }


def fill(text: str, ents: dict[str, str]) -> str:
    try:
        return text.format(**ents)
    except (KeyError, IndexError):
        return text
