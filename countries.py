"""
Authoritative list of the 195 countries supported by the World Flag Recognition System.

Scope:
- 193 United Nations (UN) member states
- 2 UN General Assembly non-member observer states:
    * Holy See (Vatican City) -> "va"
    * Palestine               -> "ps"

Total = 195 distinct classification labels.

Future Expansion Note:
To expand to additional territories or regional flags later, add entries to
ADDITIONAL_TERRITORIES (or maintain a separate config JSON) and re-run dataset
preparation + model training. The training, evaluation, and Streamlit modules
read the class list dynamically from `model/class_names.json`, so no hardcoded
class counts need to change.
"""

from __future__ import annotations

# Mapping: ISO 3166-1 alpha-2 code (lowercase, matching FlagCDN) -> official display name
UN_193_COUNTRIES: dict[str, str] = {
    "af": "Afghanistan",
    "al": "Albania",
    "dz": "Algeria",
    "ad": "Andorra",
    "ao": "Angola",
    "ag": "Antigua and Barbuda",
    "ar": "Argentina",
    "am": "Armenia",
    "au": "Australia",
    "at": "Austria",
    "az": "Azerbaijan",
    "bs": "Bahamas",
    "bh": "Bahrain",
    "bd": "Bangladesh",
    "bb": "Barbados",
    "by": "Belarus",
    "be": "Belgium",
    "bz": "Belize",
    "bj": "Benin",
    "bt": "Bhutan",
    "bo": "Bolivia",
    "ba": "Bosnia and Herzegovina",
    "bw": "Botswana",
    "br": "Brazil",
    "bn": "Brunei",
    "bg": "Bulgaria",
    "bf": "Burkina Faso",
    "bi": "Burundi",
    "cv": "Cabo Verde",
    "kh": "Cambodia",
    "cm": "Cameroon",
    "ca": "Canada",
    "cf": "Central African Republic",
    "td": "Chad",
    "cl": "Chile",
    "cn": "China",
    "co": "Colombia",
    "km": "Comoros",
    "cg": "Congo",
    "cd": "Democratic Republic of the Congo",
    "cr": "Costa Rica",
    "ci": "Cote d'Ivoire",
    "hr": "Croatia",
    "cu": "Cuba",
    "cy": "Cyprus",
    "cz": "Czechia",
    "dk": "Denmark",
    "dj": "Djibouti",
    "dm": "Dominica",
    "do": "Dominican Republic",
    "ec": "Ecuador",
    "eg": "Egypt",
    "sv": "El Salvador",
    "gq": "Equatorial Guinea",
    "er": "Eritrea",
    "ee": "Estonia",
    "sz": "Eswatini",
    "et": "Ethiopia",
    "fj": "Fiji",
    "fi": "Finland",
    "fr": "France",
    "ga": "Gabon",
    "gm": "Gambia",
    "ge": "Georgia",
    "de": "Germany",
    "gh": "Ghana",
    "gr": "Greece",
    "gd": "Grenada",
    "gt": "Guatemala",
    "gn": "Guinea",
    "gw": "Guinea-Bissau",
    "gy": "Guyana",
    "ht": "Haiti",
    "hn": "Honduras",
    "hu": "Hungary",
    "is": "Iceland",
    "in": "India",
    "id": "Indonesia",
    "ir": "Iran",
    "iq": "Iraq",
    "ie": "Ireland",
    "il": "Israel",
    "it": "Italy",
    "jm": "Jamaica",
    "jp": "Japan",
    "jo": "Jordan",
    "kz": "Kazakhstan",
    "ke": "Kenya",
    "ki": "Kiribati",
    "kp": "North Korea",
    "kr": "South Korea",
    "kw": "Kuwait",
    "kg": "Kyrgyzstan",
    "la": "Laos",
    "lv": "Latvia",
    "lb": "Lebanon",
    "ls": "Lesotho",
    "lr": "Liberia",
    "ly": "Libya",
    "li": "Liechtenstein",
    "lt": "Lithuania",
    "lu": "Luxembourg",
    "mg": "Madagascar",
    "mw": "Malawi",
    "my": "Malaysia",
    "mv": "Maldives",
    "ml": "Mali",
    "mt": "Malta",
    "mh": "Marshall Islands",
    "mr": "Mauritania",
    "mu": "Mauritius",
    "mx": "Mexico",
    "fm": "Micronesia",
    "md": "Moldova",
    "mc": "Monaco",
    "mn": "Mongolia",
    "me": "Montenegro",
    "ma": "Morocco",
    "mz": "Mozambique",
    "mm": "Myanmar",
    "na": "Namibia",
    "nr": "Nauru",
    "np": "Nepal",
    "nl": "Netherlands",
    "nz": "New Zealand",
    "ni": "Nicaragua",
    "ne": "Niger",
    "ng": "Nigeria",
    "mk": "North Macedonia",
    "no": "Norway",
    "om": "Oman",
    "pk": "Pakistan",
    "pw": "Palau",
    "pa": "Panama",
    "pg": "Papua New Guinea",
    "py": "Paraguay",
    "pe": "Peru",
    "ph": "Philippines",
    "pl": "Poland",
    "pt": "Portugal",
    "qa": "Qatar",
    "ro": "Romania",
    "ru": "Russia",
    "rw": "Rwanda",
    "kn": "Saint Kitts and Nevis",
    "lc": "Saint Lucia",
    "vc": "Saint Vincent and the Grenadines",
    "ws": "Samoa",
    "sm": "San Marino",
    "st": "Sao Tome and Principe",
    "sa": "Saudi Arabia",
    "sn": "Senegal",
    "rs": "Serbia",
    "sc": "Seychelles",
    "sl": "Sierra Leone",
    "sg": "Singapore",
    "sk": "Slovakia",
    "si": "Slovenia",
    "sb": "Solomon Islands",
    "so": "Somalia",
    "za": "South Africa",
    "ss": "South Sudan",
    "es": "Spain",
    "lk": "Sri Lanka",
    "sd": "Sudan",
    "sr": "Suriname",
    "se": "Sweden",
    "ch": "Switzerland",
    "sy": "Syria",
    "tj": "Tajikistan",
    "tz": "Tanzania",
    "th": "Thailand",
    "tl": "Timor-Leste",
    "tg": "Togo",
    "to": "Tonga",
    "tt": "Trinidad and Tobago",
    "tn": "Tunisia",
    "tr": "Turkey",
    "tm": "Turkmenistan",
    "tv": "Tuvalu",
    "ug": "Uganda",
    "ua": "Ukraine",
    "ae": "United Arab Emirates",
    "gb": "United Kingdom",
    "us": "United States",
    "uy": "Uruguay",
    "uz": "Uzbekistan",
    "vu": "Vanuatu",
    "ve": "Venezuela",
    "vn": "Vietnam",
    "ye": "Yemen",
    "zm": "Zambia",
    "zw": "Zimbabwe",
}

UN_OBSERVER_STATES: dict[str, str] = {
    "va": "Vatican City",
    "ps": "Palestine",
}

# Placeholder for future expansion (kept empty to preserve the exact 195-country scope)
ADDITIONAL_TERRITORIES: dict[str, str] = {}


def get_countries(include_additional: bool = False) -> dict[str, str]:
    """Return a dict mapping ISO alpha-2 code -> standardized country name."""
    countries = {**UN_193_COUNTRIES, **UN_OBSERVER_STATES}
    if include_additional:
        countries.update(ADDITIONAL_TERRITORIES)
    return dict(sorted(countries.items(), key=lambda item: item[1]))


def get_class_names(include_additional: bool = False) -> list[str]:
    """Return sorted list of country names matching directory-based label order."""
    return sorted(get_countries(include_additional=include_additional).values())


def get_code_by_name(country_name: str, include_additional: bool = False) -> str | None:
    """Lookup ISO alpha-2 code from a country display name."""
    reverse = {v.lower(): k for k, v in get_countries(include_additional=include_additional).items()}
    return reverse.get(country_name.lower())


def validate_country_scope() -> None:
    """Verify the exact 195-country scope has no duplicate codes or names."""
    assert len(UN_193_COUNTRIES) == 193, f"Expected 193 UN members, got {len(UN_193_COUNTRIES)}"
    assert len(UN_OBSERVER_STATES) == 2, f"Expected 2 observer states, got {len(UN_OBSERVER_STATES)}"
    overlap = set(UN_193_COUNTRIES).intersection(UN_OBSERVER_STATES)
    assert not overlap, f"Overlapping ISO codes found: {overlap}"

    countries = get_countries(include_additional=False)
    assert len(countries) == 195, f"Expected 195 total countries, got {len(countries)}"
    assert len(set(countries.values())) == 195, "Duplicate country names found!"


if __name__ == "__main__":
    validate_country_scope()
    all_countries = get_countries()
    print(f"Verified {len(all_countries)} distinct countries (193 UN + Vatican City + Palestine).")
    print("First 5:", list(all_countries.items())[:5])
    print("Last 5:", list(all_countries.items())[-5:])
