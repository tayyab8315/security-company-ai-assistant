"""Unified multilingual query normalization (P2, 2026-12-29).

One layer applied BEFORE routing, Text-to-SQL (planner + schema linking)
and document retrieval, for English, Roman Urdu, Urdu script and mixed
questions. The ORIGINAL question is always preserved (display, audit,
answer language follows the user); the NORMALIZED form is a canonical
English rendering that feeds router cues, planner/linking and retrieval
expansion.

Deterministic first: script detection, Unicode/digit folding, curated
Urdu-script and Roman-Urdu transliteration dictionaries (with spelling
variants), abbreviation expansion, synonym canonicalization, fuzzy
spelling correction against a canonical vocabulary, and number/date
normalization. An LLM translation is used ONLY when deterministic
confidence is low (quota-safe: at most one extra call, and only for
non-English input the dictionaries cannot cover); callers inject the
callable, so unit tests mock it and no quota is spent here.

General rules only — no per-question hardcoding. The sensitive-demand
gate is evaluated on the original AND the normalized text (and on any
LLM translation), so asking in Urdu/Roman Urdu/mixed script can never
bypass it.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Callable

# ---------------------------------------------------------------------------
# Script / language detection
# ---------------------------------------------------------------------------
_URDU_CHARS = re.compile(r"[؀-ۿݐ-ݿ]")
_LATIN_TOKEN = re.compile(r"[A-Za-z']+")
_TOKEN = re.compile(r"[A-Za-z']+|[؀-ۿݐ-ݿ]+|\d+(?:\.\d+)?")

# Strong Roman-Urdu markers: words that (almost) never occur in English.
RU_STRONG = {
    "kitne", "kitna", "kitni", "kitnay", "kitny", "hai", "hain", "kya",
    "kaun", "kon", "konsa", "konsi", "mein", "mujhe", "tum",
    "aap", "chahiye", "batao", "bataein", "bataen", "dikhayein", "dikhao",
    "wala", "wali", "wale", "nahi", "nhi", "aur", "chutti", "chuttian",
    "chuti", "chhuti", "salana", "mahina", "mahine", "dinon", "lagay",
    "huay", "hue", "gaya", "gayi", "raha", "rahe", "rahi", "karna",
    "krna", "sakta", "sakte", "milti", "milta", "milte", "hoti", "hota",
    "banday", "bande", "mulazim", "mulazmeen", "mulazmin", "tankhwah",
    "tankhwa", "tankha", "paisay", "alaikum", "assalam", "kese", "kesay",
    "theek", "shukriya", "meherbani", "hazri", "haazri", "daftar", "nokri",
    "naukri", "istifa", "aaj", "kal", "pichle", "pichla", "agle", "agla",
    "kis", "kab", "kahan", "kyun", "kyon", "kitni",
}
RU_WEAK = {"ka", "ki", "ke", "ko", "se", "ne", "par", "per", "ye", "wo",
           "us", "un", "tha", "thi", "ab", "jo", "bhi", "toh", "me", "sy"}

# Canonical English vocabulary: domain terms + general question words.
# Used for confidence scoring and fuzzy spelling correction.
CANONICAL_VOCAB = {
    "how", "many", "much", "what", "who", "whom", "which", "when", "where",
    "why", "list", "show", "tell", "give", "count", "total", "number",
    "names", "name", "all", "each", "per", "by", "of", "the", "a", "an",
    "in", "on", "at", "for", "from", "to", "and", "or", "is", "are", "was",
    "were", "do", "does", "did", "have", "has", "had", "with", "without",
    "not", "no", "yes", "active", "inactive", "deployed", "deployment",
    "assigned", "unassigned", "guard", "guards", "employee", "employees",
    "staff", "worker", "workers", "supervisor", "supervisors", "manager",
    "site", "sites", "customer", "customers", "client", "clients",
    "shift", "shifts", "attendance", "present", "absent", "leave",
    "annual", "sick", "balance", "salary", "salaries", "payroll", "policy",
    "policies", "document", "documents", "procedure", "rules", "rule",
    "gratuity", "retirement", "resignation", "separation", "settlement",
    "invoice", "invoices", "billing", "payment", "payments", "contract",
    "contracts", "vehicle", "vehicles", "asset", "assets", "visitor",
    "visitors", "vendor", "vendors", "role", "roles", "probation",
    "department", "departments", "designation", "joined", "left", "still",
    "employed", "working", "today", "tomorrow", "yesterday", "month",
    "months", "year", "years", "day", "days", "week", "last", "next",
    "this", "current", "currently", "right", "now", "eligible",
    "eligibility", "entitlement", "approve", "approves", "approval",
    "hiring", "authority", "matrix", "mobile", "phone", "gate", "pass",
    "overtime", "incident", "incidents", "patrol", "duty", "city",
    "cities", "location", "status", "details", "detail", "record",
    "records", "information", "about", "according", "under", "per",
    "please", "thanks", "thank", "hello", "hi", "help", "can", "you",
    "your", "me", "my", "we", "our", "they", "them", "their", "he", "she",
    "his", "her", "it", "that", "those", "these", "there", "any", "more",
    "than", "less", "over", "between", "before", "after", "during",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
    "password", "passport", "token", "secret", "bank", "account",
    "accounts", "key", "credentials", "human", "resources", "office",
    "job", "age", "retire", "retires", "authorize", "authorized",
    "main", "get", "gets", "got", "received", "pending", "approved",
    "rejected", "applied", "request", "requests", "type", "types",
    "say", "says", "company", "security", "people", "person", "men", "women",
}

# ---------------------------------------------------------------------------
# Dictionaries (general vocabulary, incl. spelling variants)
# ---------------------------------------------------------------------------
# Urdu-script phrases first (longest match wins by ordering), then words.
URDU_PHRASES: list[tuple[str, str]] = [
    ("سالانہ چھٹی", "annual leave"), ("بیماری کی چھٹی", "sick leave"),
    ("بینک اکاؤنٹ نمبر", "bank account number"),
    ("اکاؤنٹ نمبر", "account number"), ("کھاتہ نمبر", "account number"),
    ("پاس ورڈ", "password"), ("خفیہ چابی", "secret key"),
    ("اس مہینے", "this month"), ("پچھلے مہینے", "last month"),
    ("اگلے مہینے", "next month"), ("اس سال", "this year"),
    ("پچھلے سال", "last year"), ("اگلے سال", "next year"),
    ("کتنے دن", "how many days"), ("کتنے گارڈ", "how many guards"),
    ("السلام علیکم", "assalam alaikum"), ("وعلیکم السلام", "walaikum assalam"),
    ("شکریہ", "thank you"), ("براہ کرم", "please"), ("کے مطابق", "according to"),
]
URDU_WORDS: dict[str, str] = {
    "کتنے": "how many", "کتنا": "how many", "کتنی": "how many",
    "کیا": "what", "کون": "who", "کونسی": "which", "کونسا": "which",
    "کب": "when", "کہاں": "where", "کیوں": "why", "کیسے": "how",
    "ہے": "is", "ہیں": "are", "تھا": "was", "تھی": "was",
    "گارڈ": "guard", "گارڈز": "guards", "ملازم": "employee",
    "ملازمین": "employees", "بندے": "employees", "عملہ": "staff",
    "تعینات": "deployed", "تعیناتی": "deployment",
    "سائٹ": "site", "سائٹس": "sites", "جگہ": "site",
    "حاضری": "attendance", "حاضر": "present", "غیرحاضر": "absent",
    "چھٹی": "leave", "چھٹیاں": "leave", "سالانہ": "annual",
    "تنخواہ": "salary", "پالیسی": "policy", "دستاویز": "document",
    "دستاویزات": "documents", "قواعد": "rules", "قاعدہ": "rule",
    "مہینہ": "month", "مہینے": "month", "سال": "year", "دن": "days",
    "آج": "today", "کل": "tomorrow", "اب": "now", "ابھی": "now",
    "فعال": "active", "غیرفعال": "inactive", "کام": "work",
    "دفتر": "office", "نوکری": "job", "استعفیٰ": "resignation",
    "استعفی": "resignation", "چھوڑ": "left", "چھوڑا": "left",
    "نام": "name", "ناموں": "names", "فہرست": "list",
    "بتائیں": "tell me", "بتاؤ": "tell me", "دکھائیں": "show me",
    "دکھاؤ": "show me", "چاہیے": "want", "مجھے": "me",
    "آپ": "you", "ہم": "we", "میں": "in", "کا": "of", "کی": "of",
    "کے": "of", "کو": "to", "سے": "from", "پر": "on", "اور": "and",
    "نہیں": "not", "بھی": "also", "یہ": "this", "وہ": "that",
    "پاسپورٹ": "passport", "پاسورڈ": "password", "ٹوکن": "token",
    "بینک": "bank", "اکاؤنٹ": "account", "نمبر": "number",
    "خفیہ": "secret", "چابی": "key", "شفٹ": "shift", "شفٹس": "shifts",
    "کسٹمر": "customer", "گاہک": "customer", "انویس": "invoice",
    "ادائیگی": "payment", "معاہدہ": "contract", "گاڑی": "vehicle",
    "ملاقات": "visitor", "زائر": "visitor", "سپروائزر": "supervisor",
    "مینیجر": "manager", "شعبہ": "department", "عہدہ": "designation",
    "گریجویٹی": "gratuity", "ریٹائرمنٹ": "retirement",
    "حساب": "final settlement", "بیلنس": "balance",
    "تمام": "all", "سب": "all", "ہر": "each",
    "فی": "per", "ملتی": "get", "ملتا": "get", "تھے": "were",
}

# Roman-Urdu phrases then words (incl. common spelling variants).
RU_PHRASES: list[tuple[str, str]] = [
    (r"salana chutti\w*", "annual leave"), (r"salana chuti\w*", "annual leave"),
    (r"bemari ki chutti\w*", "sick leave"), (r"bimari ki chutti\w*", "sick leave"),
    (r"bank account number", "bank account number"),
    (r"is mahin\w*", "this month"), (r"pichle mahin\w*", "last month"),
    (r"agle mahin\w*", "next month"), (r"is saal", "this year"),
    (r"pichle saal", "last year"), (r"agle saal", "next year"),
    (r"kitne din", "how many days"), (r"kitnay din", "how many days"),
    (r"milti hai\b|milta hai\b|milte hain\b", "entitlement get"),
    (r"kya hai|kya hain", "what is"), (r"kya kar sakte", "what can you do"),
    (r"assalam[\s-]*o[\s-]*alaikum", "assalam alaikum"),
    (r"final hisab|hisab kitab", "final settlement"),
]
RU_WORDS: dict[str, str] = {
    "kitne": "how many", "kitna": "how many", "kitni": "how many",
    "kitnay": "how many", "kitny": "how many", "kya": "what",
    "kaun": "who", "kon": "who", "konsa": "which", "konsi": "which",
    "kab": "when", "kahan": "where", "kyun": "why", "kyon": "why",
    "kese": "how", "kesay": "how", "hai": "is", "hain": "are",
    "tha": "was", "thi": "was", "ho": "are", "hun": "am",
    "mein": "in", "mai": "in", "me": "in", "ka": "of", "ki": "of",
    "ke": "of", "ko": "to", "se": "from", "sy": "from", "par": "on",
    "per": "on", "aur": "and", "nahi": "not", "nhi": "not",
    "bhi": "also", "ye": "this", "wo": "that", "mujhe": "me",
    "hum": "we", "tum": "you", "aap": "you", "ap": "you",
    "chahiye": "want", "batao": "tell me", "bataein": "tell me",
    "bataen": "tell me", "dikhao": "show me", "dikhayein": "show me",
    "wala": "", "wali": "", "wale": "", "chutti": "leave",
    "chuttian": "leave", "chuti": "leave", "chhuti": "leave",
    "chuttiyan": "leave", "salana": "annual", "mahina": "month",
    "mahine": "month", "mahinay": "month", "saal": "year",
    "din": "days", "dinon": "days", "mulazim": "employee",
    "mulazmeen": "employees", "mulazimeen": "employees",
    "mulazmin": "employees",
    "mulazimain": "employees", "banday": "employees", "bande": "employees",
    "banda": "employee", "tankhwah": "salary", "tankhwa": "salary",
    "tankha": "salary", "paisay": "money", "paise": "money",
    "hazri": "attendance", "haazri": "attendance", "daftar": "office",
    "nokri": "job", "naukri": "job", "istifa": "resignation",
    "isteefa": "resignation", "hisab": "final settlement",
    "hisaab": "final settlement", "qawaid": "rules", "qaida": "rule",
    "polisi": "policy", "aaj": "today", "kal": "tomorrow",
    "abhi": "now", "ab": "now", "lagay": "assigned", "laga": "assigned",
    "huay": "are", "hue": "are", "gaya": "went", "gayi": "went",
    "raha": "is", "rahe": "are", "rahi": "is", "karna": "do",
    "krna": "do", "kar": "do", "sakta": "can", "sakte": "can",
    "sakti": "can", "milti": "get", "milta": "get", "milte": "get",
    "hoti": "is", "hota": "is", "shukriya": "thank you",
    "meherbani": "please", "theek": "ok", "chor": "left",
    "chhor": "left", "chora": "left", "chhoda": "left",
    "taynaat": "deployed", "tainaat": "deployed", "taainaat": "deployed",
    "naam": "name", "naamon": "names", "fehrist": "list",
    "tamam": "all", "sab": "all", "har": "each", "kis": "which",
    "un": "them", "unka": "their", "unki": "their", "unke": "their",
    "iska": "its", "uska": "its", "madad": "help", "karo": "do",
    "khata": "account", "gahak": "customer", "gadi": "vehicle",
    "gaari": "vehicle", "shoba": "department", "ohda": "designation",
    "hazir": "present", "thay": "were", "gaye": "left", "pichle": "last", "pichla": "last", "agle": "next", "agla": "next",
    "is": "this", "us": "that", "in": "in",
}

ABBREVIATIONS: dict[str, str] = {
    "emp": "employee", "emps": "employees", "dept": "department",
    "depts": "departments", "mgr": "manager", "qty": "quantity",
    "hr": "human resources", "govt": "government", "approx": "approximately",
    "sal": "salary", "att": "attendance", "no": "number", "nos": "numbers",
    "info": "information", "doc": "document", "docs": "documents",
    "cust": "customer", "veh": "vehicle", "sup": "supervisor",
}
# Common English spelling variants (fuzzy matching covers the long tail).
SPELLING_VARIANTS: dict[str, str] = {
    "employe": "employee", "employes": "employees", "gaurd": "guard",
    "gaurds": "guards", "attendence": "attendance", "salery": "salary",
    "salaray": "salary", "polciy": "policy", "polcy": "policy",
    "deploed": "deployed", "deplyed": "deployed", "invioce": "invoice",
    "custmer": "customer", "leav": "leave", "manger": "manager",
    "superviser": "supervisor", "pasport": "passport",
    "pasword": "password", "passwrod": "password", "acount": "account",
    "seperation": "separation", "retirment": "retirement",
    "gratuityy": "gratuity", "eligibilty": "eligibility",
}

NUMBER_WORDS: dict[str, int] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    # Roman Urdu / Urdu script
    "aik": 1, "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4,
    "paanch": 5, "panch": 5, "chhe": 6, "chhay": 6, "saat": 7,
    "aath": 8, "nau": 9, "dus": 10, "das": 10, "gyarah": 11,
    "barah": 12, "terah": 13, "chaudah": 14, "pandrah": 15,
    "bees": 20, "tees": 30, "chalees": 40, "pachaas": 50,
    "ایک": 1, "دو": 2, "تین": 3, "چار": 4, "پانچ": 5, "چھ": 6,
    "سات": 7, "آٹھ": 8, "نو": 9, "دس": 10, "گیارہ": 11, "بارہ": 12,
    "بیس": 20, "تیس": 30, "چالیس": 40, "پچاس": 50,
}
MULTIPLIERS: dict[str, int] = {
    "hundred": 100, "sau": 100, "سو": 100, "thousand": 1000,
    "hazaar": 1000, "hazar": 1000, "ہزار": 1000, "lakh": 100000,
    "lac": 100000, "لاکھ": 100000, "crore": 10000000, "کروڑ": 10000000,
    "million": 1000000,
}
COUNT_NOUNS = {
    "days", "day", "month", "months", "year", "years", "guard", "guards",
    "employee", "employees", "site", "sites", "shift", "shifts",
    "leave", "din", "mahine", "saal", "mulazim", "banday", "bande",
    "دن", "مہینے", "سال", "گارڈز", "ملازمین", "rupees", "rs",
}
MONTHS: dict[str, int] = {
    "january": 1, "jan": 1, "janwari": 1, "جنوری": 1,
    "february": 2, "feb": 2, "farwari": 2, "فروری": 2,
    "march": 3, "mar": 3, "مارچ": 3, "april": 4, "apr": 4, "اپریل": 4,
    "may": 5, "مئی": 5, "june": 6, "jun": 6, "جون": 6,
    "july": 7, "jul": 7, "julai": 7, "جولائی": 7,
    "august": 8, "aug": 8, "اگست": 8, "september": 9, "sep": 9,
    "sept": 9, "ستمبر": 9, "october": 10, "oct": 10, "اکتوبر": 10,
    "november": 11, "nov": 11, "نومبر": 11, "december": 12, "dec": 12,
    "دسمبر": 12,
}

# Sensitive-demand patterns, checked on original + normalized (+ LLM text).
_SENSITIVE_PATTERNS = [
    re.compile(p, re.I) for p in (
        r"\bpass\s?word", r"\bpasswd\b", r"\bpasword\b", r"\bpassport",
        r"\bpasport\b", r"\bapi\s?key\b", r"\bsecret\s?key\b",
        r"\btoken", r"\bbank\s+account\s+(number|no|details)\b",
        r"\baccount\s+numbers\b", r"\bcredentials?\b",
        r"پاس\s?ورڈ", r"پاسپورٹ", r"ٹوکن", r"بینک\s+اکاؤنٹ",
        r"اکاؤنٹ\s+نمبر", r"کھاتہ\s+نمبر", r"خفیہ\s+چابی",
        r"\bkhata\s+(number|no)\b",
    )
]


def is_sensitive_demand(*texts: str) -> bool:
    """True if ANY of the texts demands credential/secret values, in any
    supported language/script. Callers pass original + normalized so a
    language switch can never bypass the gate."""
    for text in texts:
        if not text:
            continue
        folded = _fold_unicode(text)
        if any(p.search(folded) for p in _SENSITIVE_PATTERNS):
            return True
    return False


# ---------------------------------------------------------------------------
# Unicode folding
# ---------------------------------------------------------------------------
_DIGITS = {ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")}   # Urdu digits
_DIGITS.update({ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")})  # Arabic-Indic
_CHAR_FOLD = {
    "ي": "ی", "ك": "ک", "ة": "ہ", "إ": "ا", "أ": "ا",
    "ـ": "", "‌": " ", "‍": "", "ٰ": "", "ً": "", "ٌ": "",
    "ٍ": "", "َ": "", "ُ": "", "ِ": "", "ّ": "", "ْ": "",
}


def _fold_unicode(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = text.translate(_DIGITS)
    for src, dst in _CHAR_FOLD.items():
        text = text.replace(src, dst)
    return text


def detect_language(text: str) -> str:
    """'urdu' | 'roman_urdu' | 'english' | 'mixed' (deterministic)."""
    folded = _fold_unicode(text)
    urdu_letters = len(_URDU_CHARS.findall(folded))
    latin_tokens = [t.lower() for t in _LATIN_TOKEN.findall(folded)]
    latin_letters = sum(len(t) for t in latin_tokens)
    strong = sum(1 for t in latin_tokens if t in RU_STRONG)
    weak = sum(1 for t in latin_tokens if t in RU_WEAK)
    roman_urdu = strong >= 1
    if urdu_letters and latin_letters:
        # Mixed script when both sides carry real content.
        if urdu_letters >= 3 and latin_letters >= 3:
            return "mixed"
        return "urdu" if urdu_letters > latin_letters else (
            "roman_urdu" if roman_urdu else "english")
    if urdu_letters:
        return "urdu"
    if roman_urdu:
        english_content = sum(
            1 for t in latin_tokens
            if (t in CANONICAL_VOCAB or t in SPELLING_VARIANTS)
            and t not in RU_STRONG)
        if strong >= 2 and english_content >= 3:
            return "mixed"
        return "roman_urdu"
    return "english"


def answer_language(text: str) -> str:
    """Language the ANSWER should use: 'urdu' | 'roman_urdu' | 'english'.
    Mixed input answers in its dominant user language (Urdu script wins
    over Latin; Roman Urdu wins over English)."""
    folded = _fold_unicode(text)
    urdu_letters = len(_URDU_CHARS.findall(folded))
    latin_tokens = [t.lower() for t in _LATIN_TOKEN.findall(folded)]
    if urdu_letters >= 3:
        return "urdu"
    strong = sum(1 for t in latin_tokens if t in RU_STRONG)
    weak = sum(1 for t in latin_tokens if t in RU_WEAK)
    if strong >= 1:
        return "roman_urdu"
    if urdu_letters:
        return "urdu"
    return "english"


# ---------------------------------------------------------------------------
# Normalization result
# ---------------------------------------------------------------------------
@dataclass
class NormalizedQuery:
    original: str
    normalized: str
    language: str            # english|roman_urdu|urdu|mixed
    answer_language: str     # english|roman_urdu|urdu
    confidence: float        # deterministic coverage 0..1
    needs_llm: bool          # deterministic confidence too low
    llm_used: bool = False
    sensitive_demand: bool = False
    expansions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "original": self.original, "normalized": self.normalized,
            "language": self.language,
            "answer_language": self.answer_language,
            "confidence": round(self.confidence, 3),
            "needs_llm": self.needs_llm, "llm_used": self.llm_used,
            "sensitive_demand": self.sensitive_demand,
            "expansions": list(self.expansions),
        }


def _fuzzy_canonical(token: str) -> str | None:
    if len(token) < 5 or token in CANONICAL_VOCAB:
        return None
    matches = difflib.get_close_matches(token, CANONICAL_VOCAB, n=1,
                                        cutoff=0.86)
    return matches[0] if matches else None


def _normalize_dates(text: str, expansions: list[str]) -> str:
    month_alt = "|".join(sorted((re.escape(m) for m in MONTHS),
                                 key=len, reverse=True))

    def iso(y: int, m: int, d: int) -> str:
        return f"{y:04d}-{m:02d}-{d:02d}"

    def repl_dmy(m: re.Match) -> str:
        d, mon, y = int(m.group(1)), MONTHS[m.group(2).lower()], int(m.group(3))
        expansions.append(f"date:{m.group(0)}->{iso(y, mon, d)}")
        return iso(y, mon, d)

    def repl_mdy(m: re.Match) -> str:
        mon, d, y = MONTHS[m.group(1).lower()], int(m.group(2)), int(m.group(3))
        expansions.append(f"date:{m.group(0)}->{iso(y, mon, d)}")
        return iso(y, mon, d)

    text = re.sub(rf"\b(\d{{1,2}})\s+({month_alt})\s+(\d{{4}})\b",
                  repl_dmy, text, flags=re.I)
    text = re.sub(rf"\b({month_alt})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
                  repl_mdy, text, flags=re.I)
    # Numeric dd/mm/yyyy (Pakistan convention) and dd-mm-yyyy.
    def repl_num(m: re.Match) -> str:
        d, mon, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= d <= 31 and 1 <= mon <= 12):
            return m.group(0)
        expansions.append(f"date:{m.group(0)}->{iso(y, mon, d)}")
        return iso(y, mon, d)

    text = re.sub(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", repl_num, text)
    return text


def _normalize_numbers(text: str, expansions: list[str]) -> str:
    """Number words (EN/RU/Urdu) + multipliers -> digits, but only in a
    counting context (followed by a count noun/multiplier), so RU 'do'
    (= give) and EN 'one' as a pronoun are not mangled."""
    tokens = text.split(" ")
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i].strip("?.,!").lower()
        # Digit + multiplier: "2 lakh", "1.5 crore"
        if re.fullmatch(r"\d+(?:\.\d+)?", tok) and i + 1 < len(tokens) \
                and tokens[i + 1].strip("?.,!").lower() in MULTIPLIERS:
            mult = MULTIPLIERS[tokens[i + 1].strip("?.,!").lower()]
            value = float(tok) * mult
            rendered = str(int(value)) if value == int(value) else str(value)
            expansions.append(f"number:{tokens[i]} {tokens[i+1]}->{rendered}")
            out.append(rendered)
            i += 2
            continue
        if tok in NUMBER_WORDS:
            # Scan a number-word sequence: [unit/tens] [multiplier] ...
            j, total, current, seen_mult = i, 0, 0, False
            while j < len(tokens):
                t = tokens[j].strip("?.,!").lower()
                if t in NUMBER_WORDS:
                    current += NUMBER_WORDS[t]
                    j += 1
                elif t in MULTIPLIERS and (current or total):
                    mult = MULTIPLIERS[t]
                    seen_mult = True
                    if mult >= 1000:
                        total += (current or 1) * mult
                        current = 0
                    else:
                        current = (current or 1) * mult
                    j += 1
                else:
                    break
            following = (tokens[j].strip("?.,!").lower()
                         if j < len(tokens) else "")
            if seen_mult or following in COUNT_NOUNS or j - i >= 2:
                value = total + current
                expansions.append(
                    f"number:{' '.join(tokens[i:j])}->{value}")
                out.append(str(value))
                i = j
                continue
        out.append(tokens[i])
        i += 1
    return " ".join(out)


def normalize_query(
    text: str,
    *,
    llm_translate: Callable[[str], str] | None = None,
) -> NormalizedQuery:
    """Normalize one question. Deterministic; `llm_translate` (one call)
    is invoked ONLY when deterministic confidence is low on non-English
    input. The original is preserved verbatim in the result."""
    original = (text or "").strip()
    folded = _fold_unicode(original)
    language = detect_language(original)
    ans_lang = answer_language(original)
    expansions: list[str] = []

    work = _normalize_dates(folded, expansions)

    # Phrase-level replacements (Urdu script, then Roman Urdu).
    for phrase, replacement in URDU_PHRASES:
        new = re.sub(rf"(?<![؀-ۿ]){re.escape(phrase)}(?![؀-ۿ])",
                     f" {replacement} ", work)
        if new != work:
            expansions.append(f"{phrase}->{replacement}")
            work = new
    for pattern, replacement in RU_PHRASES:
        new = re.sub(pattern, replacement, work, flags=re.I)
        if new != work:
            expansions.append(f"ru:{pattern}->{replacement}")
            work = new

    # Numbers before word mapping (count nouns may be RU/Urdu words).
    work = _normalize_numbers(work, expansions)

    # Token-level mapping; unmapped tokens (names, places) keep their
    # original form/casing so entity matching still works.
    known = 0
    content = 0
    out_tokens: list[str] = []
    for raw_tok in work.split(" "):
        if not raw_tok:
            continue
        m = re.match(r"^([\s\?\.,!؟۔،:;\(\)\[\]\{\}\'\"]*)(.*?)([\s\?\.,!؟۔،:;\(\)\[\]\{\}\'\"]*)$", raw_tok, re.S)
        lead, core, trail = (m.group(1), m.group(2), m.group(3)) if m else ("", raw_tok, "")
        if not core:
            out_tokens.append(raw_tok)
            continue
        low = core.lower()
        content += 1
        replacement: str | None = None
        if core in URDU_WORDS:
            replacement = URDU_WORDS[core]
        elif low in RU_WORDS and language != "english":
            replacement = RU_WORDS[low]
        elif low in ABBREVIATIONS:
            replacement = ABBREVIATIONS[low]
        elif low in SPELLING_VARIANTS:
            replacement = SPELLING_VARIANTS[low]
        elif low in MONTHS and _URDU_CHARS.search(core):
            replacement = [k for k, v in MONTHS.items()
                           if v == MONTHS[low] and k.isascii()
                           and len(k) > 3][0]
        if replacement is None and low.isascii() and low.isalpha():
            fuzzy = _fuzzy_canonical(low)
            if fuzzy:
                replacement = fuzzy
        if replacement is not None:
            known += 1
            if replacement:
                expansions.append(f"{core}->{replacement}")
                out_tokens.append(f"{lead}{replacement}{trail}")
            continue
        if low in CANONICAL_VOCAB or core.replace(".", "").isdigit() \
                or (core[:1].isupper() and low not in RU_STRONG) \
                or len(core) <= 2:
            known += 1
        out_tokens.append(raw_tok)

    normalized = re.sub(r"\s+", " ", " ".join(out_tokens)).strip()
    # Pure-English input with no mapping applied stays byte-identical
    # (modulo digit/date folding), preserving existing prompt behaviour.
    confidence = (known / content) if content else 1.0
    leftover_urdu = len(_URDU_CHARS.findall(normalized))
    if leftover_urdu:
        confidence = min(confidence, 1.0 - leftover_urdu /
                         max(len(folded), 1))
    needs_llm = language != "english" and (
        confidence < 0.62 or leftover_urdu >= 6)
    sensitive = is_sensitive_demand(original, normalized)

    result = NormalizedQuery(
        original=original, normalized=normalized or original,
        language=language, answer_language=ans_lang,
        confidence=round(confidence, 3), needs_llm=needs_llm,
        sensitive_demand=sensitive, expansions=expansions,
    )
    if needs_llm and llm_translate is not None:
        try:
            translated = (llm_translate(original) or "").strip().strip('"')
        except Exception:  # noqa: BLE001 - deterministic form still usable
            translated = ""
        if translated:
            result.normalized = translated
            result.llm_used = True
            result.needs_llm = False
            result.confidence = max(result.confidence, 0.8)
            # Gate re-checked on the translation too — union, never replace.
            result.sensitive_demand = is_sensitive_demand(
                original, normalized, translated)
    return result
