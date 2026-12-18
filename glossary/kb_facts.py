"""General-knowledge articles and questions for the search-first scenario (gen_glossary.py
`general_search`). Each article exists in Hebrew, Arabic and English. The snippet a search returns
is the article's first sentence, which never contains the answer, so snippet-mode searches need a fetch.
"""

CONTINENTS = {
    "europe": {"he": "אירופה", "ar": "أوروبا", "en": "Europe"},
    "asia": {"he": "אסיה", "ar": "آسيا", "en": "Asia"},
    "africa": {"he": "אפריקה", "ar": "أفريقيا", "en": "Africa"},
    "north_america": {"he": "צפון אמריקה", "ar": "أمريكا الشمالية", "en": "North America"},
    "south_america": {"he": "דרום אמריקה", "ar": "أمريكا الجنوبية", "en": "South America"},
    "oceania": {"he": "אוקיאניה", "ar": "أوقيانوسيا", "en": "Oceania"},
}

# id, continent, name (he, ar, en), capital (he, ar, en), currency (he, ar, en)
COUNTRIES = [
    ("france", "europe", ("צרפת", "فرنسا", "France"), ("פריז", "باريس", "Paris"), ("האירו", "اليورو", "the euro")),
    ("germany", "europe", ("גרמניה", "ألمانيا", "Germany"), ("ברלין", "برلين", "Berlin"), ("האירו", "اليورو", "the euro")),
    ("italy", "europe", ("איטליה", "إيطاليا", "Italy"), ("רומא", "روما", "Rome"), ("האירו", "اليورو", "the euro")),
    ("spain", "europe", ("ספרד", "إسبانيا", "Spain"), ("מדריד", "مدريد", "Madrid"), ("האירו", "اليورو", "the euro")),
    ("greece", "europe", ("יוון", "اليونان", "Greece"), ("אתונה", "أثينا", "Athens"), ("האירו", "اليورو", "the euro")),
    ("portugal", "europe", ("פורטוגל", "البرتغال", "Portugal"), ("ליסבון", "لشبونة", "Lisbon"), ("האירו", "اليورو", "the euro")),
    ("netherlands", "europe", ("הולנד", "هولندا", "the Netherlands"), ("אמסטרדם", "أمستردام", "Amsterdam"), ("האירו", "اليورو", "the euro")),
    ("poland", "europe", ("פולין", "بولندا", "Poland"), ("ורשה", "وارسو", "Warsaw"), ("הזלוטי הפולני", "الزلوتي البولندي", "the Polish zloty")),
    ("sweden", "europe", ("שוודיה", "السويد", "Sweden"), ("סטוקהולם", "ستوكهولم", "Stockholm"), ("הכתר השוודי", "الكرونة السويدية", "the Swedish krona")),
    ("norway", "europe", ("נורווגיה", "النرويج", "Norway"), ("אוסלו", "أوسلو", "Oslo"), ("הכתר הנורווגי", "الكرونة النرويجية", "the Norwegian krone")),
    ("switzerland", "europe", ("שווייץ", "سويسرا", "Switzerland"), ("ברן", "برن", "Bern"), ("הפרנק השווייצרי", "الفرنك السويسري", "the Swiss franc")),
    ("uk", "europe", ("בריטניה", "المملكة المتحدة", "the United Kingdom"), ("לונדון", "لندن", "London"), ("הלירה שטרלינג", "الجنيه الإسترليني", "the pound sterling")),
    ("japan", "asia", ("יפן", "اليابان", "Japan"), ("טוקיו", "طوكيو", "Tokyo"), ("הין היפני", "الين الياباني", "the Japanese yen")),
    ("china", "asia", ("סין", "الصين", "China"), ("בייג'ינג", "بكين", "Beijing"), ("היואן הסיני", "اليوان الصيني", "the Chinese yuan")),
    ("india", "asia", ("הודו", "الهند", "India"), ("ניו דלהי", "نيودلهي", "New Delhi"), ("הרופי ההודי", "الروبية الهندية", "the Indian rupee")),
    ("south-korea", "asia", ("דרום קוריאה", "كوريا الجنوبية", "South Korea"), ("סיאול", "سيول", "Seoul"), ("הוון הדרום קוריאני", "الوون الكوري الجنوبي", "the South Korean won")),
    ("jordan", "asia", ("ירדן", "الأردن", "Jordan"), ("עמאן", "عمّان", "Amman"), ("הדינר הירדני", "الدينار الأردني", "the Jordanian dinar")),
    ("egypt", "africa", ("מצרים", "مصر", "Egypt"), ("קהיר", "القاهرة", "Cairo"), ("הלירה המצרית", "الجنيه المصري", "the Egyptian pound")),
    ("morocco", "africa", ("מרוקו", "المغرب", "Morocco"), ("רבאט", "الرباط", "Rabat"), ("הדירהם המרוקאי", "الدرهم المغربي", "the Moroccan dirham")),
    ("canada", "north_america", ("קנדה", "كندا", "Canada"), ("אוטווה", "أوتاوا", "Ottawa"), ("הדולר הקנדי", "الدولار الكندي", "the Canadian dollar")),
    ("mexico", "north_america", ("מקסיקו", "المكسيك", "Mexico"), ("מקסיקו סיטי", "مكسيكو سيتي", "Mexico City"), ("הפסו המקסיקני", "البيزو المكسيكي", "the Mexican peso")),
    ("brazil", "south_america", ("ברזיל", "البرازيل", "Brazil"), ("ברזיליה", "برازيليا", "Brasília"), ("הריאל הברזילאי", "الريال البرازيلي", "the Brazilian real")),
    ("argentina", "south_america", ("ארגנטינה", "الأرجنتين", "Argentina"), ("בואנוס איירס", "بوينس آيرس", "Buenos Aires"), ("הפסו הארגנטינאי", "البيزو الأرجنتيني", "the Argentine peso")),
    ("australia", "oceania", ("אוסטרליה", "أستراليا", "Australia"), ("קנברה", "كانبرا", "Canberra"), ("הדולר האוסטרלי", "الدولار الأسترالي", "the Australian dollar")),
]

EVAL_ARTICLES = {"canada", "morocco", "sweden", "south-korea"}

LEAP = {
    "id": "leap-year",
    "title": {"he": "שנה מעוברת", "ar": "السنة الكبيسة", "en": "Leap year"},
    "text": {
        "he": "שנה מעוברת היא שנה שבה מוסיפים יום אחד ללוח השנה כדי שיתאים לשנת השמש. בלוח הגרגוריאני יש בשנה מעוברת 366 ימים, ובחודש פברואר יש בה 29 ימים.",
        "ar": "السنة الكبيسة سنة يُضاف إليها يوم واحد لتتوافق مع السنة الشمسية. في التقويم الميلادي يكون عدد أيام السنة الكبيسة 366 يوماً، ويكون شهر فبراير فيها 29 يوماً.",
        "en": "A leap year is a year with one extra day added to keep the calendar in line with the solar year. In the Gregorian calendar a leap year has 366 days, and February has 29 days.",
    },
}

ARTICLE_TEXT = {
    "he": "{c} היא מדינה ב{cont}. עיר הבירה שלה היא {cap}, והמטבע הרשמי שלה הוא {cur}.",
    "ar": "{c} دولة في {cont}. عاصمتها {cap}، وعملتها الرسمية {cur}.",
    "en": "{C} is a country in {cont}. Its capital is {cap}, and its official currency is {cur}.",
}

# kind -> lang -> (question templates, answer template, query template)
QUESTIONS = {
    "capital": {
        "he": (["מה בירת {c}?", "מהי עיר הבירה של {c}?", "איזו עיר היא הבירה של {c}?"],
               "בירת {c} היא {cap}.", "בירת {c}"),
        "ar": (["ما عاصمة {c}؟", "ما هي عاصمة {c}؟", "أي مدينة هي عاصمة {c}؟"],
               "عاصمة {c} هي {cap}.", "عاصمة {c}"),
        "en": (["What's the capital of {c}?", "What is the capital city of {c}?", "Which city is the capital of {c}?"],
               "The capital of {c} is {cap}.", "capital of {c}"),
    },
    "currency": {
        "he": (["מה המטבע של {c}?", "באיזה מטבע משתמשים ב{c}?", "מהו המטבע הרשמי של {c}?"],
               "המטבע הרשמי של {c} הוא {cur}.", "המטבע של {c}"),
        "ar": (["ما عملة {c}؟", "ما هي العملة الرسمية في {c}؟", "ما العملة المستخدمة في {c}؟"],
               "العملة الرسمية في {c} هي {cur}.", "عملة {c}"),
        "en": (["What currency does {c} use?", "What is the official currency of {c}?", "What's the currency of {c}?"],
               "The official currency of {c} is {cur}.", "currency of {c}"),
    },
}
LEAP_QUESTIONS = {
    "he": [("כמה ימים יש בשנה מעוברת בלוח הגרגוריאני?", "בלוח הגרגוריאני יש בשנה מעוברת 366 ימים.", "שנה מעוברת"),
           ("כמה ימים יש בפברואר בשנה מעוברת לפי הלוח הגרגוריאני?", "בשנה מעוברת יש בפברואר 29 ימים.", "פברואר שנה מעוברת")],
    "ar": [("كم عدد أيام السنة الكبيسة؟", "عدد أيام السنة الكبيسة في التقويم الميلادي 366 يوماً.", "السنة الكبيسة"),
           ("كم يوماً في شهر فبراير في السنة الكبيسة؟", "يكون شهر فبراير في السنة الكبيسة 29 يوماً.", "فبراير السنة الكبيسة")],
    "en": [("How many days are in a leap year?", "A leap year has 366 days in the Gregorian calendar.", "leap year days"),
           ("How many days does February have in a leap year?", "In a leap year, February has 29 days.", "February leap year")],
}


def _cap(s):
    return s[:1].upper() + s[1:]


def articles(ids=None):
    out = []
    for cid, cont, name, cap, cur in COUNTRIES:
        if ids is not None and cid not in ids:
            continue
        a = {"id": cid, "title": {}, "text": {}}
        for i, L in enumerate(("he", "ar", "en")):
            title = name[i][4:] if L == "en" and name[i].startswith("the ") else name[i]
            a["title"][L] = title
            a["text"][L] = ARTICLE_TEXT[L].format(c=name[i], C=_cap(name[i]), cont=CONTINENTS[cont][L], cap=cap[i], cur=cur[i])
        out.append(a)
    if ids is None or LEAP["id"] in ids:
        out.append(LEAP)
    return out


def questions(ids):
    """[{qid, lang, question, answer, query, article}] for the given article ids."""
    out = []
    for cid, cont, name, cap, cur in COUNTRIES:
        if cid not in ids:
            continue
        for kind, by_lang in QUESTIONS.items():
            for i, L in enumerate(("he", "ar", "en")):
                qs, ans, query = by_lang[L]
                f = dict(c=name[i], cap=cap[i], cur=cur[i])
                for j, q in enumerate(qs):
                    out.append({"qid": f"{cid}-{kind}-{L}-{j}", "lang": L, "question": q.format(**f),
                                "answer": ans.format(**f), "query": query.format(**f), "article": cid})
    if LEAP["id"] in ids:
        for L, items in LEAP_QUESTIONS.items():
            for j, (q, ans, query) in enumerate(items):
                out.append({"qid": f"leap-{L}-{j}", "lang": L, "question": q, "answer": ans, "query": query,
                            "article": LEAP["id"]})
    return out


def all_ids():
    return {c[0] for c in COUNTRIES} | {LEAP["id"]}
