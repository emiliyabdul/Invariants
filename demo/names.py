"""Material names for the demo. The dataset has formulas only, so names come from here.

Curated names exist only for well-known superconductors that are in the data (each key is
an exact formula). Pure elements are named after the element. Everything else is searchable
by formula or by element names ("copper oxide", "magnesium boron").
"""
import re

SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As "
           "Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu "
           "Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()
NAMES = ("hydrogen helium lithium beryllium boron carbon nitrogen oxygen fluorine neon sodium magnesium "
         "aluminium silicon phosphorus sulfur chlorine argon potassium calcium scandium titanium vanadium "
         "chromium manganese iron cobalt nickel copper zinc gallium germanium arsenic selenium bromine "
         "krypton rubidium strontium yttrium zirconium niobium molybdenum technetium ruthenium rhodium "
         "palladium silver cadmium indium tin antimony tellurium iodine xenon caesium barium lanthanum "
         "cerium praseodymium neodymium promethium samarium europium gadolinium terbium dysprosium holmium "
         "erbium thulium ytterbium lutetium hafnium tantalum tungsten rhenium osmium iridium platinum gold "
         "mercury thallium lead bismuth polonium astatine radon").split()
assert len(SYMBOLS) == len(NAMES) == 86

ELEMENT_NAMES = dict(zip(SYMBOLS, NAMES))
NAME_TO_SYMBOL = {n: s for s, n in ELEMENT_NAMES.items()} | {"aluminum": "Al", "cesium": "Cs", "sulphur": "S"}
WORD_TO_SYMBOL = NAME_TO_SYMBOL | {"oxide": "O", "oxides": "O"}

CURATED = {
    "YBa2Cu3O7": "YBCO, yttrium barium copper oxide",
    "MgB2": "magnesium diboride",
    "Nb3Sn": "niobium-tin (triniobium tin)",
    "Bi2Sr2CaCu2O8": "BSCCO-2212, bismuth strontium calcium copper oxide",
    "Bi2Sr2Ca2Cu3O10": "BSCCO-2223, bismuth strontium calcium copper oxide",
    "HgBa2Ca2Cu3O8": "Hg-1223, mercury barium calcium copper oxide",
    "Tl2Ba2Ca2Cu3O10": "Tl-2223, thallium barium calcium copper oxide",
    "LaFeAsO": "lanthanum iron arsenide oxide (iron pnictide, 1111 family)",
    "Ba0.6K0.4Fe2As2": "potassium-doped barium iron arsenide (iron pnictide, 122 family)",
}


def material_name(formulas, elements):
    """Curated name if any formula matches; the element's name for a pure element; else None."""
    for f in formulas:
        if f in CURATED:
            return CURATED[f]
    if len(elements) == 1:
        return ELEMENT_NAMES[next(iter(elements))]
    return None


def query_elements(q):
    """Element symbols if every word of `q` is an element name or 'oxide', else None."""
    words = q.lower().replace(",", " ").replace("-", " ").split()
    if words and all(w in WORD_TO_SYMBOL for w in words):
        return {WORD_TO_SYMBOL[w] for w in words}
    return None


# Anion suffixes, in the same priority order as the frontend (first one present wins).
ANIONS = (("O", "oxide"), ("F", "fluoride"), ("Cl", "chloride"), ("Br", "bromide"), ("I", "iodide"),
          ("S", "sulfide"), ("Se", "selenide"), ("Te", "telluride"), ("N", "nitride"), ("P", "phosphide"),
          ("As", "arsenide"), ("Sb", "antimonide"), ("C", "carbide"), ("B", "boride"), ("Si", "silicide"),
          ("Ge", "germanide"), ("H", "hydride"))
_FORMULA_ELEMENT = re.compile(r"([A-Z][a-z]?)([0-9.]*)")


def formula_elements(formula):
    """Element symbols of a formula in order of appearance: "YBa2Cu3O7" -> [Y, Ba, Cu, O]."""
    return list(dict.fromkeys(m.group(1) for m in _FORMULA_ELEMENT.finditer(formula)))


def generated_name(elements):
    """Name from composition: element names in the given order, the anion as an -ide suffix.

    Mirrors genName in the frontend so search results match what the page shows:
    {"Fe", "Se"} -> "iron selenide"; a single element -> its own name.
    """
    els = list(elements)
    if len(els) == 1:
        return ELEMENT_NAMES.get(els[0], els[0])
    anion = next((a for a in ANIONS if a[0] in els), None)
    rest = [ELEMENT_NAMES.get(s, s) for s in els if not anion or s != anion[0]]
    return " ".join(rest) + (" " + anion[1] if anion else "")


# (id, expected display formula, short, long): well-known superconductors, ids in the cleaned data.
EXAMPLES = (
    (74, "YBa2Cu3O7", "YBCO", "Yttrium barium copper oxide"),
    (2014, "HgBa2Ca2Cu3O8", "Hg-1223", "Mercury barium calcium copper oxide"),
    (363, "Bi2CaSr2Cu2O8", "Bi-2212", "Bismuth strontium calcium copper oxide"),
    (716, "Tl2Ba2Ca2Cu3O10", "Tl-2223", "Thallium barium calcium copper oxide"),
    (8, "Sr0.15La1.85CuO4", "LSCO", "Lanthanum strontium copper oxide"),
    (7176, "B2Mg", "MgB\u2082", "Magnesium diboride"),
    (7566, "Nb3Sn", "Nb\u2083Sn", "Niobium-tin"),
    (12690, "BaFe2As2", "BaFe\u2082As\u2082", "Barium iron arsenide"),
    (12726, "FeSe", "FeSe", "Iron selenide"),
    (7192, "NbSe2", "NbSe\u2082", "Niobium diselenide"),
    (1502, "Cs3C60", "Cs\u2083C\u2086\u2080", "Caesium fulleride"),
    (4276, "Sr2RuO4", "Sr\u2082RuO\u2084", "Strontium ruthenate"),
    (7200, "CeCu2Si2", "CeCu\u2082Si\u2082", "Cerium copper silicide"),
)
