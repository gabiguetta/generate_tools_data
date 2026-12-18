"""Generate Hebrew / Arabic / English glossary-tool conversations in the same row format as
convert_toucan.py output. Standard library only, so it runs on the air-gapped machine.

Usage:
  python gen_glossary.py --out-dir ../data/out [--glossary seed_glossary.json] [--n 4000] [--n-eval 300]
                         [--seed 0] [--distractors ../data/out/toucan_sft_qwen.jsonl] [--config cfg.json] [--native]

Writes glossary_train.jsonl, glossary_eval.jsonl and glossary_config.json (the effective config; point
$GLOSSARY_CONFIG at it when the eval registry should rank results the same way). The eval file uses
held-out entries (EVAL_IDS), held-out knowledge-base articles and held-out tool names, so it measures
transfer, not memory.

What the data teaches (each part has a knob in DEFAULT_CONFIG):
  - Policy: a "required" system prompt (always search, answer only from tool results) or the optional
    prompts. General-knowledge questions come in pairs: the required half searches a knowledge base,
    the optional half answers directly. Glossary and internal-term questions always search.
  - Ranked results: internal searches return 3-5 entries with the right one not always first; in
    snippet mode the model fetches the entry by id before answering.
  - Self-rephrasing: exact-match dictionaries return nothing for a variant form (article, gershayim,
    digits, hyphen); the model retries with the canonical form. A real miss gets one or two rephrased
    searches before the answer: abstain under the required policy, labelled general fallback otherwise.
  - Chains: an internal definition names another entry; the model extracts it and looks it up (2-3 hops),
    writing a short note of what it found and what is still missing before each follow-up call.

Glossary entry: {"id", "domain", "internal": bool, "term": {lang: str}, "variants": {lang: [str]},
                 "definition": {lang: str}, optional "refs": [entry ids named in the definition],
                 optional "chain_questions": {lang: [questions that need the refs]},
                 optional "eval": true to hold the entry out of training (as EVAL_IDS does)}.
Internal entries are served by a monolingual dictionary in each language they have a definition in
(not English); general entries by a bilingual glossary tool. Replace or extend seed_glossary.json.

Each row has "meta": policy (required/optional), question_type (no_call/general/internal), behaviors,
call_roles (one per tool call: gold = must happen, probe = a search that found nothing, search =
free-text query whose wording may differ), gold_ranks and pair_id.
"""
import argparse
import copy
import json
import os
import random
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glossary_tools as gt  # noqa: E402
import kb_facts  # noqa: E402

LANGS = gt.LANGS
LANG_CODE_NAME = gt.LANG_CODE_NAME

DEFAULT_CONFIG = {
    "scenario_weights": {"hit_single": 17, "parallel": 7, "miss": 10, "retry": 4, "translate": 5, "multi_turn": 9,
                         "no_call": 8, "list_domain": 3, "general_search": 7, "exact_reform": 8, "chain": 12},
    "required_frac": 0.4,          # rows with a required-search system prompt
    "optional_system_frac": 0.3,   # optional-policy rows that still get an (optional) system prompt
    "exact_frac": 0.5,             # internal dictionaries that match the exact term only
    "snippet_frac": 0.3,           # searches that return snippets + ids, so the model must fetch
    "max_reformulations": 2,       # self-made rephrasings of one lookup before giving up
    "fetch_note_frac": 0.6,        # a short note before a fetch call
    "kb_tool_frac": 0.2,           # unused knowledge-base tool offered next to the glossary tools
    "kb_answer_prefix_frac": 0.5,  # "according to the knowledge base, ..." in required-search answers
    "max_rows_per_term": 60,       # rows that may look up one term (term/query/word/phrase argument); 0 = no cap
    "ranking": dict(gt.RANKING),   # n_results [lo, hi], rank_weights for positions 1..5, snippet_frac
}

IN_LANG = {
    "he": {"he": "בעברית", "ar": "בערבית", "en": "באנגלית"},
    "ar": {"he": "بالعبرية", "ar": "بالعربية", "en": "بالإنجليزية"},
    "en": {"he": "in Hebrew", "ar": "in Arabic", "en": "in English"},
}
LANG_ADJ = {
    "he": {"he": "העברי", "ar": "הערבי", "en": "האנגלי"},
    "ar": {"he": "العبري", "ar": "العربي", "en": "الإنجليزي"},
    "en": {"he": "Hebrew", "ar": "Arabic", "en": "English"},
}
DOMAIN_NAMES = {
    "finance": {"he": "כספים", "ar": "المالية", "en": "finance"},
    "it": {"he": "מערכות מידע", "ar": "تقنية المعلومات", "en": "IT"},
    "legal": {"he": "משפט", "ar": "القانون", "en": "legal"},
    "medical": {"he": "רפואה", "ar": "الطب", "en": "medical"},
    "hr": {"he": "משאבי אנוש", "ar": "الموارد البشرية", "en": "HR"},
    "engineering": {"he": "הנדסה", "ar": "الهندسة", "en": "engineering"},
    "management": {"he": "ניהול", "ar": "الإدارة", "en": "management"},
    "internal": {"he": "נהלים פנימיים", "ar": "الإجراءات الداخلية", "en": "internal procedures"},
}

EVAL_IDS = {"legal-guarantee", "med-vaccine", "med-endurance", "int-quiet-window", "int-transit-card",
            "int-flex-day", "int-form-14", "int-outage-ar", "int-oncall-ar", "int-line5-ar"}

# Terms that are in no glossary. Every one has at least one rephrasing (MISS_REFORM) that is tried
# before answering. Terms with an established general meaning (GENERAL_MEANING) get a labelled general
# explanation under the optional policy; internal-sounding terms never get a guess.
MISSING_TERMS = {
    "he": ["אינפלציה", "רווח גולמי", "מסגרת אשראי", "מסלול סגול", "טופס 12", "חלון אדום",
           "שרת פרוקסי", "ועדת חמישי", "תיק לבן", "מחזור הכנסות", "נוהל כתום"],
    "ar": ["التضخم", "الربح الإجمالي", "الحد الائتماني", "المسار البنفسجي", "النموذج 12",
           "لجنة الخميس", "الخادم الوكيل", "الملف الأبيض", "حجم الإيرادات"],
    "en": ["gross margin", "credit line", "purple track", "form 12", "proxy server", "white folder"],
}
MISS_REFORM = {
    "אינפלציה": ["האינפלציה"], "רווח גולמי": ["הרווח הגולמי"], "מסגרת אשראי": ["מסגרת האשראי"],
    "מסלול סגול": ["המסלול הסגול"], "טופס 12": ["טופס-12", "טופס שתים עשרה"], "חלון אדום": ["החלון האדום"],
    "שרת פרוקסי": ["פרוקסי", "שרת מתווך"], "ועדת חמישי": ["ועדת יום חמישי"], "תיק לבן": ["התיק הלבן"],
    "מחזור הכנסות": ["מחזור ההכנסות"], "נוהל כתום": ["הנוהל הכתום"],
    "التضخم": ["تضخم"], "الربح الإجمالي": ["ربح إجمالي", "إجمالي الربح"], "الحد الائتماني": ["حد ائتماني", "سقف الائتمان"],
    "المسار البنفسجي": ["مسار بنفسجي"], "النموذج 12": ["نموذج 12", "النموذج-12"], "لجنة الخميس": ["لجنة يوم الخميس"],
    "الخادم الوكيل": ["خادم وكيل", "البروكسي"], "الملف الأبيض": ["ملف أبيض"], "حجم الإيرادات": ["حجم إيرادات"],
    "gross margin": ["gross profit margin"], "credit line": ["line of credit"], "purple track": ["purple-track"],
    "form 12": ["form-12", "form twelve"], "proxy server": ["proxy"], "white folder": ["white file"],
}

# ---------------------------------------------------------------- user-side phrasing

ASK = {
    "he": ["מה זה {t}?", "מה הפירוש של \"{t}\"?", "תוכל להסביר לי מה המשמעות של {t}?",
           "נתקלתי במונח \"{t}\" במסמך. מה הוא אומר?", "מה ההגדרה של {t} במילון המונחים?",
           "בדוק בבקשה במילון מה זה \"{t}\".", "מישהו בישיבה אמר \"{t}\" ולא הבנתי. למה הכוונה?",
           "{t} - מה זה אומר?"],
    "ar": ["ما معنى {t}؟", "ما المقصود بـ\"{t}\"؟", "هل يمكنك أن تشرح لي معنى \"{t}\"؟",
           "صادفت مصطلح \"{t}\" في أحد المستندات، ماذا يعني؟", "ابحث في القاموس عن معنى \"{t}\" من فضلك.",
           "ما تعريف \"{t}\" في قاموس المصطلحات؟", "ذكر أحد الزملاء \"{t}\" في الاجتماع ولم أفهم. ما المقصود؟",
           "{t}: ماذا يعني هذا المصطلح؟"],
    "en": ["What does \"{t}\" mean?", "Can you look up \"{t}\" in the glossary?",
           "I came across the term \"{t}\" in a document. What does it mean?",
           "What's the definition of {t}?", "Someone in the meeting said \"{t}\". What is that?"],
}
ASK_FOREIGN = {  # term is in another language than the question
    "he": ["מה פירוש המונח {adj} \"{t}\"?", "יש לי את המונח {adj} \"{t}\". מה המשמעות שלו?",
           "מה המשמעות של המונח {adj} \"{t}\"?"],
    "ar": ["ما معنى المصطلح {adj} \"{t}\"؟", "لدي المصطلح {adj} \"{t}\"، فما معناه؟",
           "ماذا يعني المصطلح {adj} \"{t}\"؟"],
    "en": ["What does the {adj} term \"{t}\" mean?", "Can you explain the {adj} term \"{t}\"?"],
}
EXPLAIN_IN = {"he": " תסביר בבקשה {lang}.", "ar": " اشرح لي ذلك {lang} من فضلك.", "en": " Please explain {lang}."}
ASK_MANY = {
    "he": ["מה הפירוש של המונחים הבאים: {ts}?", "תבדוק לי במילון את {ts}.", "אני צריך הגדרות ל-{ts}."],
    "ar": ["ما معنى المصطلحات التالية: {ts}؟", "ابحث لي في القاموس عن {ts}.", "أحتاج تعريفات لـ{ts}."],
    "en": ["What do these terms mean: {ts}?", "Look up {ts} in the glossary for me.", "I need definitions for {ts}."],
}
AND = {"he": " ו", "ar": " و", "en": " and "}
ASK_TRANSLATE = {
    "he": ["איך אומרים \"{t}\" {lang}?", "מה המונח {lang} ל\"{t}\"?", "מה המקבילה {lang} ל\"{t}\"?"],
    "ar": ["كيف نقول \"{t}\" {lang}؟", "ما المصطلح المقابل لـ\"{t}\" {lang}؟", "ما هو \"{t}\" {lang}؟"],
    "en": ["How do you say \"{t}\" {lang}?", "What's the term for \"{t}\" {lang}?", "Translate the term \"{t}\" {lang}, please."],
}
ASK_LIST = {
    "he": ["אילו מונחים יש במילון בתחום {d}?", "תראה לי את רשימת המונחים בתחום {d}."],
    "ar": ["ما المصطلحات الموجودة في القاموس في مجال {d}؟", "اعرض لي قائمة المصطلحات في مجال {d}."],
    "en": ["Which terms does the glossary have for {d}?", "Show me the glossary terms in {d}."],
}
FOLLOWUP_EXPLAIN_IN = {
    "he": ["ואפשר את זה גם {lang}?", "תוכל לתת לי את ההסבר {lang}?"],
    "ar": ["وهل يمكنني الحصول على الشرح {lang} أيضاً؟", "هل يمكنك إعطائي الشرح {lang}؟"],
    "en": ["Can I get that {lang} too?", "Could you give me the explanation {lang}?"],
}
FOLLOWUP_NEXT = {
    "he": ["ומה זה \"{t}\"?", "תודה. ומה לגבי {t}?", "ועוד אחד: {t}"],
    "ar": ["وما معنى \"{t}\"؟", "شكراً. وماذا عن \"{t}\"؟", "ومصطلح آخر: {t}"],
    "en": ["And what about \"{t}\"?", "Thanks. What does {t} mean?", "One more: {t}"],
}
THANKS = {
    "he": [("תודה!", "בשמחה! אם יש עוד מונחים לבדוק, אשמח לעזור."),
           ("מעולה, זה מה שהייתי צריך.", "טוב לשמוע. אפשר לפנות אליי עם כל מונח נוסף.")],
    "ar": [("شكراً!", "على الرحب والسعة! إذا كانت هناك مصطلحات أخرى تريد البحث عنها فأنا جاهز للمساعدة."),
           ("ممتاز، هذا ما كنت أحتاجه.", "يسعدني أنني ساعدت. يمكنك سؤالي عن أي مصطلح آخر.")],
    "en": [("Thanks!", "You're welcome! Let me know if there are other terms to look up."),
           ("Great, that's what I needed.", "Glad it helped. Ask me about any other term.")],
}
CHAIN_GENERIC = {
    "he": "מה זה \"{x}\", ומה צריך לדעת על מה שמוזכר בהגדרה שלו?",
    "ar": "ما معنى \"{x}\"، وما الذي يجب معرفته عمّا يرد في تعريفه؟",
    "en": "What is \"{x}\", and what does its definition refer to?",
}

# Questions that need no tool even when tools are offered, under either policy. General-knowledge
# questions are not here: they are in general_search, where the policy decides.
NO_CALL_FIXED = {
    "he": [("שלום, מה שלומך?", "שלום! הכול טוב, תודה. במה אפשר לעזור?"),
           ("בוקר טוב!", "בוקר טוב! במה אפשר לעזור היום?"),
           ("תודה על העזרה אתמול.", "בשמחה! אם צריך עוד משהו, אני כאן."),
           ("תרגם לאנגלית: \"הפגישה נדחתה למחר\"", "\"The meeting has been postponed to tomorrow.\""),
           ("תרגם לאנגלית: \"הדוח יישלח עד סוף השבוע\"", "\"The report will be sent by the end of the week.\""),
           ("תרגם לאנגלית: \"המשרד סגור ביום שישי\"", "\"The office is closed on Friday.\""),
           ("תרגם לאנגלית: \"נא לאשר את ההזמנה\"", "\"Please confirm the order.\""),
           ("תכתוב משפט פתיחה קצר למייל שמודיע על פגישה ביום ראשון.",
            "שלום לכולם, רציתי לעדכן שנקבעה פגישה ליום ראשון. פרטים נוספים יישלחו בהמשך."),
           ("נסח הודעה קצרה שאני מתעכב בעשר דקות לפגישה.",
            "היי, אני מתעכב בכעשר דקות ואגיע לפגישה בהקדם. סליחה על העיכוב."),
           ("תקצר את המשפט: \"אנחנו רוצים להודיע לכם שהישיבה שתוכננה ליום שלישי בבוקר לא תתקיים במועד הזה\".",
            "\"הישיבה שתוכננה ליום שלישי בבוקר לא תתקיים במועד הזה.\"")],
    "ar": [("مرحباً، كيف حالك؟", "مرحباً! أنا بخير، شكراً لسؤالك. كيف يمكنني مساعدتك؟"),
           ("صباح الخير!", "صباح النور! كيف يمكنني مساعدتك اليوم؟"),
           ("شكراً على مساعدتك أمس.", "على الرحب والسعة! إذا احتجت إلى أي شيء آخر فأنا هنا."),
           ("ترجم إلى الإنجليزية: \"تم تأجيل الاجتماع إلى الغد\"", "\"The meeting has been postponed to tomorrow.\""),
           ("ترجم إلى الإنجليزية: \"سيتم إرسال التقرير بحلول نهاية الأسبوع\"", "\"The report will be sent by the end of the week.\""),
           ("ترجم إلى الإنجليزية: \"المكتب مغلق يوم الجمعة\"", "\"The office is closed on Friday.\""),
           ("ترجم إلى الإنجليزية: \"يرجى تأكيد الطلب\"", "\"Please confirm the order.\""),
           ("اكتب لي جملة قصيرة لتهنئة زميل بترقيته.", "مبارك الترقية! تستحقها عن جدارة، وأتمنى لك المزيد من النجاح."),
           ("اكتب رسالة قصيرة أعتذر فيها عن التأخر عشر دقائق عن الاجتماع.",
            "مرحباً، سأتأخر نحو عشر دقائق عن الاجتماع. أعتذر عن ذلك وسأصل في أقرب وقت.")],
    "en": [("Hi, how are you?", "Hi! I'm doing well, thanks. How can I help?"),
           ("Good morning!", "Good morning! What can I help you with today?"),
           ("Translate to Hebrew: \"The meeting was moved to tomorrow\"", "\"הפגישה הועברה למחר\""),
           ("Translate to Hebrew: \"Please confirm the order\"", "\"נא לאשר את ההזמנה\""),
           ("Translate to Arabic: \"The office is closed on Friday\"", "\"المكتب مغلق يوم الجمعة\""),
           ("Write a one-line reminder about tomorrow's 10:00 meeting.", "Reminder: we're meeting tomorrow at 10:00."),
           ("Shorten this: \"We would like to let you know that the meeting planned for Tuesday morning will not take place at that time.\"",
            "\"The Tuesday morning meeting won't take place as scheduled.\"")],
}
NO_CALL_ARITH = {
    "he": [("כמה זה {a} כפול {b}?", "{a} כפול {b} שווה {p}."), ("כמה זה {a} ועוד {b}?", "{a} ועוד {b} שווה {s}."),
           ("חשב בבקשה {a} כפול {b}.", "{a} × {b} = {p}.")],
    "ar": [("كم يساوي {a} ضرب {b}؟", "{a} ضرب {b} يساوي {p}."), ("كم يساوي {a} زائد {b}؟", "{a} زائد {b} يساوي {s}."),
           ("احسب {a} × {b} من فضلك.", "{a} × {b} = {p}.")],
    "en": [("What's {a} times {b}?", "{a} times {b} is {p}."), ("What is {a} plus {b}?", "{a} plus {b} is {s}."),
           ("Calculate {a} × {b}, please.", "{a} × {b} = {p}.")],
}
NO_CALL_SORT = {"he": ("סדר את המספרים {xs} מהקטן לגדול.", ", "), "ar": ("رتب الأرقام {xs} من الأصغر إلى الأكبر.", "، "),
                "en": ("Sort {xs} from smallest to largest.", ", ")}
NO_CALL_MINUTES = {"he": ("כמה דקות יש ב-{h} שעות?", "ב-{h} שעות יש {m} דקות."),
                   "ar": ("كم دقيقة في {h} ساعات؟", "في {h} ساعات {m} دقيقة."),
                   "en": ("How many minutes are in {h} hours?", "There are {m} minutes in {h} hours.")}

# Optional policy: tools when needed.
SYSTEM_PROMPTS = {
    "he": ["אתה עוזר פנימי של החברה. ענה בשפה שבה המשתמש פונה אליך.",
           "אתה עוזר שמסביר מונחים מקצועיים לעובדים. אל תמציא הגדרות: השתמש בכלים כשצריך."],
    "ar": ["أنت مساعد داخلي للشركة. أجب باللغة التي يكتب بها المستخدم.",
           "أنت مساعد يشرح المصطلحات المهنية للموظفين. لا تخترع تعريفات، واستخدم الأدوات عند الحاجة."],
    "en": ["You are the company's internal assistant. Answer in the language the user writes in.",
           "You help employees understand professional terminology. Do not invent definitions; use the tools when needed."],
}
# Required policy: search before any information question; answer only from tool results.
REQUIRED_PROMPTS = {
    "he": ["לפני כל תשובה חובה לחפש בכלים הזמינים. ענה רק על סמך מה שהכלים החזירו.",
           "אתה עוזר שעונה אך ורק על סמך תוצאות החיפוש. אל תענה מהזיכרון, גם אם אתה בטוח בתשובה.",
           "חפש תמיד לפני שאתה עונה על שאלה עובדתית או על מונח. אם החיפוש לא מצא תשובה, אמור זאת ואל תשלים מהידע שלך.",
           "השתמש בכלי החיפוש בכל שאלה שדורשת מידע. מותר לך להסתמך רק על המידע שחזר מהכלים.",
           "אתה עוזר מבוסס מקורות: כל עובדה בתשובה חייבת להגיע מתוצאות הכלים.",
           "אל תסתמך על ידע כללי. בכל שאלת מידע, חפש קודם וענה לפי התוצאות בלבד.",
           "מדיניות: חיפוש לפני תשובה, תמיד. אם אין מידע בתוצאות, השב שלא נמצא מידע.",
           "ענה רק ממה שמופיע בתוצאות הכלים. אם המידע לא נמצא, אמור שלא מצאת, ואל תנחש."],
    "ar": ["قبل كل إجابة يجب أن تبحث باستخدام الأدوات المتاحة. أجب فقط بناءً على ما تعيده الأدوات.",
           "أنت مساعد يجيب حصرياً بالاعتماد على نتائج البحث. لا تجب من ذاكرتك حتى لو كنت متأكداً من الإجابة.",
           "ابحث دائماً قبل الإجابة عن أي سؤال معلوماتي أو عن أي مصطلح. إذا لم يجد البحث إجابة فقل ذلك ولا تُكمل من معرفتك.",
           "استخدم أداة البحث في كل سؤال يحتاج إلى معلومات. يُسمح لك بالاعتماد فقط على المعلومات التي تعيدها الأدوات.",
           "أنت مساعد يعتمد على المصادر: يجب أن تأتي كل معلومة في إجابتك من نتائج الأدوات.",
           "لا تعتمد على المعرفة العامة. في كل سؤال معلوماتي، ابحث أولاً وأجب وفق النتائج فقط.",
           "السياسة: البحث قبل الإجابة دائماً. إذا لم تتضمن النتائج المعلومة، فأجب بأنه لم يتم العثور عليها.",
           "أجب فقط مما يرد في نتائج الأدوات. إذا لم تجد المعلومة فقل إنك لم تجدها، ولا تخمّن."],
    "en": ["Always search with the available tools before answering. Answer only from what the tools return.",
           "You answer strictly from search results. Do not answer from memory, even if you are sure of the answer.",
           "Search before answering any factual or terminology question. If the search finds nothing, say so and do not fill in from your own knowledge.",
           "Use the search tools for every question that needs information. You may rely only on information returned by the tools.",
           "You are a source-grounded assistant: every fact in your answer must come from tool results.",
           "Do not rely on general knowledge. For any information question, search first and answer from the results only.",
           "Policy: search before answering, always. If the results don't contain the information, reply that it wasn't found.",
           "Answer only from what appears in the tool results. If you can't find the information, say so; don't guess."],
}

# ---------------------------------------------------------------- assistant-side phrasing

PREAMBLE = {
    "he": ["אבדוק במילון המונחים.", "בודק את זה במילון.", "רגע, אחפש את המונח."],
    "ar": ["سأبحث في قاموس المصطلحات.", "دعني أتحقق من ذلك في القاموس.", "لحظة، سأبحث عن المصطلح."],
    "en": ["Let me check the glossary.", "I'll look that up.", "One moment, searching for the term."],
}
KB_PREAMBLE = {
    "he": ["אחפש את זה במאגר.", "אבדוק את זה בחיפוש."],
    "ar": ["سأبحث عن ذلك في قاعدة المعرفة.", "دعني أتحقق من ذلك بالبحث."],
    "en": ["Let me search for that.", "I'll check the knowledge base."],
}
KB_PREFIX = {"he": "לפי המאגר, ", "ar": "وفقاً لقاعدة المعرفة، ", "en": "According to the knowledge base, "}
HIT = {
    "he": ["**{t}** ({d}): {def}", "לפי מילון המונחים, \"{t}\" פירושו: {def}", "המונח \"{t}\" מוגדר כך: {def}",
           "{t} - {def}"],
    "ar": ["**{t}** ({d}): {def}", "وفقاً لقاموس المصطلحات، مصطلح \"{t}\" يعني: {def}", "يُعرَّف مصطلح \"{t}\" كما يلي: {def}",
           "{t}: {def}"],
    "en": ["**{t}** ({d}): {def}", "According to the glossary, \"{t}\" means: {def}", "The term \"{t}\" is defined as: {def}",
           "{t}: {def}"],
}
CALLED = {  # "<in T> it is called X."
    "he": "{lang} המונח נקרא \"{x}\".", "ar": "ويُسمّى هذا المصطلح {lang} \"{x}\".", "en": "{lang_cap} it is called \"{x}\".",
}
GENERAL_MEANING = {
    "אינפלציה": "עלייה מתמשכת ברמת המחירים הכללית במשק, שמשמעותה ירידה בכוח הקנייה של הכסף.",
    "רווח גולמי": "ההכנסות ממכירות פחות עלות המכר, לפני הוצאות תפעול, מימון ומסים.",
    "מסגרת אשראי": "הסכום המרבי שבנק או גוף פיננסי מאפשר ללקוח לנצל כהלוואה או כמשיכת יתר.",
    "שרת פרוקסי": "שרת מתווך בין המחשב של המשתמש לשרתים אחרים ברשת, שמעביר את הבקשות בשמו. משמש לסינון, לאבטחה, לאחסון במטמון או להסתרת כתובת ה-IP.",
    "מחזור הכנסות": "סך ההכנסות ממכירות בתקופה מסוימת, לפני ניכוי הוצאות.",
    "التضخم": "ارتفاع مستمر في المستوى العام للأسعار، يعني انخفاض القوة الشرائية للنقود.",
    "الربح الإجمالي": "الإيرادات من المبيعات مطروحاً منها تكلفة البضاعة المباعة، قبل المصروفات التشغيلية والتمويلية والضرائب.",
    "الحد الائتماني": "أقصى مبلغ يسمح البنك أو الجهة المالية للعميل باستخدامه كقرض أو سحب على المكشوف.",
    "الخادم الوكيل": "خادم وسيط بين جهاز المستخدم والخوادم الأخرى على الشبكة، يمرّر الطلبات نيابة عنه، ويُستخدم للتصفية أو الحماية أو التخزين المؤقت أو إخفاء عنوان IP.",
    "حجم الإيرادات": "إجمالي الإيرادات التي تحققها الشركة من بيع منتجاتها أو خدماتها خلال فترة محددة، قبل خصم المصروفات.",
    "gross margin": "Revenue minus the cost of goods sold, often expressed as a percentage of revenue.",
    "credit line": "The maximum amount a bank or lender lets a customer borrow as needed, up to an agreed limit.",
    "proxy server": "An intermediary server that forwards requests between a user's device and other servers, used for filtering, security, caching or hiding the IP address.",
}
# After at least one rephrased search found nothing. MISS_ALT never guesses a meaning.
MISS_ALT = {
    "he": ["לא מצאתי את \"{t}\" במילון, גם לא בצורה \"{alt}\". אין לי הגדרה מוסמכת עבורו; כדאי לבדוק את האיות או לפנות לאחראים על המילון.",
           "המונח \"{t}\" לא מופיע במילון (חיפשתי גם \"{alt}\"), ולכן אין לי מידע עליו."],
    "ar": ["لم أجد \"{t}\" في القاموس، ولا بصيغة \"{alt}\". لا أملك تعريفاً معتمداً له؛ يُفضَّل التحقق من الكتابة أو التواصل مع المسؤولين عن القاموس.",
           "مصطلح \"{t}\" غير موجود في القاموس (بحثت أيضاً عن \"{alt}\")، لذلك لا تتوفر لدي معلومات عنه."],
    "en": ["I couldn't find \"{t}\" in the glossary, not even as \"{alt}\". I don't have an official definition for it; check the spelling or ask the glossary owners.",
           "\"{t}\" isn't in the glossary (I also searched for \"{alt}\"), so I have no information about it."],
}
MISS_FALLBACK_ALT = {  # optional policy, established general term: missing first, then a labelled general explanation
    "he": ["לא מצאתי את \"{t}\" במילון, גם לא בצורה \"{alt}\", ולכן אין לו הגדרה רשמית אצלנו. באופן כללי, ולא לפי המילון: {g}",
           "המונח \"{t}\" לא מופיע במילון (חיפשתי גם \"{alt}\"). במשמעות הכללית המקובלת (זו לא הגדרה רשמית של המילון): {g} אם המונח משמש אצלכם במשמעות אחרת, כדאי לבדוק מול האחראים על המילון."],
    "ar": ["لم أجد \"{t}\" في القاموس، ولا بصيغة \"{alt}\"، لذلك لا يوجد له تعريف معتمد لدينا. بشكل عام، وليس وفق القاموس: {g}",
           "مصطلح \"{t}\" غير موجود في القاموس (بحثت أيضاً عن \"{alt}\"). معناه العام المتعارف عليه (وليس تعريفاً رسمياً من القاموس): {g} أما إذا كان يُستخدم لديكم بمعنى آخر، فمن الأفضل التحقق مع المسؤولين عن القاموس."],
    "en": ["I couldn't find \"{t}\" in the glossary, not even as \"{alt}\", so there's no official definition for it here. In general terms, not from the glossary: {g}",
           "\"{t}\" isn't in the glossary (I also searched for \"{alt}\"). Its common general meaning (not an official glossary definition): {g} If it's used differently in your team, check with the glossary owners."],
}
MISS_SHORT_ALT = {"he": "לא נמצא במילון (גם לא \"{alt}\").", "ar": "غير موجود في القاموس (ولا بصيغة \"{alt}\").",
                  "en": "not in the glossary (nor \"{alt}\")."}
FALLBACK_SHORT = {"he": " באופן כללי (לא מהמילון): {g}", "ar": " بشكل عام (ليس من القاموس): {g}",
                  "en": " Generally (not from the glossary): {g}"}
MANY_INTRO = {"he": "הנה ההגדרות:", "ar": "إليك التعريفات:", "en": "Here are the definitions:"}
RETRY = {
    "he": "המונח לא נמצא בצורה הזו, אבל המילון מציע את \"{c}\". אבדוק אותו.",
    "ar": "لم يُعثر على المصطلح بهذه الصيغة، لكن القاموس يقترح \"{c}\". سأبحث عنه.",
    "en": "That form isn't in the glossary, but it suggests \"{c}\". Let me look that up.",
}
REFORM_EMPTY = {
    "he": ["לא נמצאו תוצאות עבור \"{q}\". אנסה לחפש בצורה אחרת: \"{q2}\".",
           "אין תוצאות ל\"{q}\". אולי המונח כתוב במילון אחרת; אחפש \"{q2}\"."],
    "ar": ["لم يتم العثور على نتائج لـ\"{q}\". سأجرّب صيغة أخرى: \"{q2}\".",
           "لا توجد نتائج لـ\"{q}\". ربما كُتب المصطلح بصيغة مختلفة؛ سأبحث عن \"{q2}\"."],
    "en": ["No results for \"{q}\". I'll try another form: \"{q2}\".",
           "Nothing came back for \"{q}\". The glossary may spell it differently; searching \"{q2}\"."],
}
REFORM_NOMATCH = {
    "he": ["התוצאות לא כוללות את \"{q}\" עצמו. אנסה לחפש \"{q2}\"."],
    "ar": ["لا تتضمن النتائج \"{q}\" نفسه. سأبحث عن \"{q2}\"."],
    "en": ["None of the results is \"{q}\" itself. I'll search for \"{q2}\"."],
}
FETCH_NOTE = {
    "he": "הרשומה המתאימה היא \"{t}\" (תוצאה {r}). אפתח אותה כדי לקרוא את ההגדרה המלאה.",
    "ar": "المدخل المطابق هو \"{t}\" (النتيجة {r}). سأفتحه لقراءة التعريف الكامل.",
    "en": "The matching entry is \"{t}\" (result {r}). I'll open it to read the full definition.",
}
KB_FETCH_NOTE = {
    "he": "המאמר הרלוונטי הוא \"{t}\", אבל בקטע אין את התשובה. אפתח את המאמר המלא.",
    "ar": "المقال المناسب هو \"{t}\"، لكن المقتطف لا يتضمن الإجابة. سأفتح المقال كاملاً.",
    "en": "The relevant article is \"{t}\", but the snippet doesn't have the answer. I'll open the full article.",
}
CHAIN_NOTE = {
    "he": ["ההגדרה של \"{x}\" מפנה אל \"{y}\". חסר לי עדיין מידע על \"{y}\", אז אחפש אותו.",
           "מצאתי ש\"{x}\" קשור ל\"{y}\". חסר: מה המילון אומר על \"{y}\"."],
    "ar": ["يشير تعريف \"{x}\" إلى \"{y}\". ما زلت أحتاج إلى معلومات عن \"{y}\"، لذا سأبحث عنه.",
           "وجدت أن المصطلح \"{x}\" مرتبط بالمصطلح \"{y}\". الناقص: ما يقوله القاموس عن \"{y}\"."],
    "en": ["The definition of \"{x}\" points to \"{y}\". I still need details on \"{y}\", so I'll look it up.",
           "Found that \"{x}\" depends on \"{y}\". Still missing: what the glossary says about \"{y}\"."],
}
CHAIN_INTRO = {"he": "לפי המילון:", "ar": "وفقاً للقاموس:", "en": "According to the glossary:"}
TRANSLATED = {
    "he": ["{lang} אומרים \"{x}\" (תחום: {d}).", "המונח {lang} הוא \"{x}\"."],
    "ar": ["يُقال {lang} \"{x}\" (المجال: {d}).", "المصطلح {lang} هو \"{x}\"."],
    "en": ["{lang_cap} it's \"{x}\" ({d}).", "The term for it {lang} is \"{x}\"."],
}
LIST_INTRO = {"he": "אלה המונחים בתחום {d} במילון:", "ar": "هذه هي المصطلحات في مجال {d} في القاموس:",
              "en": "These are the glossary terms in the {d} domain:"}

DISTRACTORS = [
    {"name": "get_weather", "description": "Get the current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}},
    {"name": "calculator", "description": "Evaluate an arithmetic expression.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}},
    {"name": "send_email", "description": "Send an email to a colleague.",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}},
    {"name": "create_calendar_event", "description": "Create a calendar event.",
     "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "start": {"type": "string", "description": "ISO 8601 start time"}, "duration_minutes": {"type": "integer"}}, "required": ["title", "start"]}},
    {"name": "get_exchange_rate", "description": "Get the exchange rate between two currencies.",
     "parameters": {"type": "object", "properties": {"base": {"type": "string"}, "quote": {"type": "string"}}, "required": ["base", "quote"]}},
    {"name": "search_documents", "description": "Full-text search over the company's shared documents. Returns titles and snippets.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer", "default": 5}}, "required": ["query"]}},
]


def call(name, args):
    return {"type": "function", "function": {"name": name, "arguments": args}}


def jdump(obj, rng):
    return json.dumps(obj, ensure_ascii=False, indent=rng.choice([None, None, 2]))


def other_lang(e):
    return next(L for L in e["definition"] if L != "en")


# ---------------------------------------------------------------- conversation builders

class Gen:
    def __init__(self, rng, cfg, asked, pool, articles, kb_questions, distractor_pool, tool_names):
        self.rng, self.cfg = rng, cfg
        full = lambda e: all(L in e["term"] and L in e["definition"] for L in LANGS)  # noqa: E731
        self.asked_general = [e for e in asked if not e["internal"] and full(e)]
        self.asked_internal = [e for e in asked if e["internal"]]
        self.pool = pool
        self.by_id = {e["id"]: e for e in pool}
        self.articles, self.kbq = articles, kb_questions
        self.dpool = distractor_pool
        pick_names = lambda xs: [n for n in xs if n in tool_names] or xs  # noqa: E731
        self.names = {"bil": pick_names(gt.BILINGUAL_NAMES), "int": pick_names(gt.INTERNAL_NAMES),
                      "fetch": pick_names(gt.FETCH_NAMES), "kbs": pick_names(gt.KB_SEARCH_NAMES),
                      "kbf": pick_names(gt.KB_FETCH_NAMES)}
        self.start_row("optional")

    # ------------------------------------------------ per-row state

    def start_row(self, policy):
        self.policy, self.behaviors, self.roles, self.gold_ranks, self.ctx = policy, set(), [], [], {}

    def finish(self, subset, qtype, main, msgs, tools=None, pair_id=None):
        for m in msgs:  # Qwen's template expects content on every message
            m.setdefault("content", "")
        return {"subset": subset, "tools": tools if tools is not None else self.tools_for(*main), "messages": msgs,
                "meta": {"policy": self.policy, "question_type": qtype, "behaviors": sorted(self.behaviors),
                         "call_roles": list(self.roles), "gold_ranks": list(self.gold_ranks), "pair_id": pair_id}}

    # ------------------------------------------------ helpers

    def pick(self, xs):
        return self.rng.choice(xs)

    def bilingual(self):
        return gt.Bilingual.random(self.rng, self.names["bil"], self.pool)

    def new_internal(self, lang, exact=None):
        exact = self.rng.random() < self.cfg["exact_frac"] if exact is None else exact
        snippets = self.rng.random() < self.cfg["snippet_frac"]
        it = gt.InternalSearch.random(self.rng, self.names["int"], self.pool, lang, exact, snippets)
        fetch = gt.FetchEntry.random(self.rng, self.names["fetch"], self.pool) if snippets else None
        return it, fetch

    def tools_for(self, *main):
        specs = [t.spec for t in main]
        if not any(isinstance(t, gt.KBSearch) for t in main) and self.rng.random() < self.cfg["kb_tool_frac"]:
            specs.append(gt.KBSearch.random(self.rng, self.names["kbs"], self.articles, False).spec)
        k = self.rng.choice([0, 1, 2, 2, 3, 4])
        specs += [gt.fn(d) if "type" not in d else d for d in self.rng.sample(self.dpool, min(k, len(self.dpool)))]
        self.rng.shuffle(specs)
        return specs

    def system(self, lang):
        if self.policy == "required":
            return [{"role": "system", "content": self.pick(REQUIRED_PROMPTS[lang])}]
        if self.rng.random() < self.cfg["optional_system_frac"]:
            return [{"role": "system", "content": self.pick(SYSTEM_PROMPTS[lang])}]
        return []

    def asst_call(self, lang, calls, note=None, preamble=PREAMBLE):
        if note is None:
            note = self.pick(preamble[lang]) if self.rng.random() < 0.3 else ""
        return {"role": "assistant", "content": note, "tool_calls": calls}

    def tool_msg(self, result):
        return {"role": "tool", "content": jdump(result, self.rng)}

    def hit_text(self, t_lang, shown_term, entry, src_lang):
        txt = self.pick(HIT[t_lang]).format(t=shown_term, d=DOMAIN_NAMES[entry["domain"]][t_lang], **{"def": entry["definition"][t_lang]})
        eq = entry["term"].get(t_lang)
        if src_lang != t_lang and eq and eq != shown_term:
            lang = IN_LANG[t_lang][t_lang]
            txt += " " + CALLED[t_lang].format(lang=lang, lang_cap=lang[:1].upper() + lang[1:], x=eq)
        return txt

    def miss_answer(self, lang, term, tried):
        alt = tried[-1]
        g = GENERAL_MEANING.get(term)
        if g and self.policy == "optional":
            self.behaviors.add("labelled_fallback")
            return self.pick(MISS_FALLBACK_ALT[lang]).format(t=term, alt=alt, g=g)
        self.behaviors.add("abstain_after_retry")
        return self.pick(MISS_ALT[lang]).format(t=term, alt=alt)

    def miss_short(self, lang, term, alt):
        g = GENERAL_MEANING.get(term)
        out = MISS_SHORT_ALT[lang].format(alt=alt)
        if g and self.policy == "optional":
            self.behaviors.add("labelled_fallback")
            return out + FALLBACK_SHORT[lang].format(g=g)
        self.behaviors.add("abstain_after_retry")
        return out

    def ask_term(self, u, s, term, t):
        q = self.pick(ASK[u]).format(t=term) if s == u else self.pick(ASK_FOREIGN[u]).format(t=term, adj=LANG_ADJ[u][s])
        if t != u:
            q += EXPLAIN_IN[u].format(lang=IN_LANG[u][t])
        return q

    def langs(self):
        u = self.rng.choices(LANGS, weights=[45, 40, 15])[0]
        s = u if self.rng.random() < 0.6 else self.pick([L for L in LANGS if L != u])
        t = u if self.rng.random() < 0.85 else self.pick([L for L in LANGS if L != u])
        return u, s, t

    def user_lang(self):
        return self.rng.choices(LANGS, weights=[45, 40, 15])[0]

    def more_reformulations(self, attempt):
        return attempt < self.cfg["max_reformulations"] and (attempt == 0 or self.rng.random() < 0.5)

    # ------------------------------------------------ lookup engines

    def lookup_bilingual(self, bil, u, term, s, t, note=None):
        """Bilingual lookup; on a miss without suggestions, rephrase (MISS_REFORM). -> msgs, entry, tried"""
        msgs, tried, q = [], [], term
        for attempt in range(1 + self.cfg["max_reformulations"]):
            res, e = bil.lookup(q, s, t)
            msgs += [self.asst_call(u, [call(bil.name, bil.args(q, s, t))], note), self.tool_msg(res)]
            tried.append(q)
            self.roles.append("gold" if e else "probe")
            if e:
                return msgs, e, tried
            alts = [x for x in MISS_REFORM.get(term, []) if x not in tried]
            if not alts or not self.more_reformulations(attempt):
                break
            note = self.pick(REFORM_EMPTY[u]).format(q=q, q2=alts[0])
            self.behaviors.add("self_reformulate")
            q = alts[0]
        return msgs, None, tried

    def search_internal(self, it, fetch, u, query, note=None):
        """Ranked internal search, with exact-mode rephrasing, snippet fetch and rephrasing on a miss.
        -> msgs, entry or None, queries tried"""
        msgs, tried, q = [], [], query
        L = it.lang
        for attempt in range(1 + self.cfg["max_reformulations"]):
            args = it.args(q, self.rng)
            res, gold, pos = it.search(args)
            msgs += [self.asst_call(u, [call(it.name, args)], note), self.tool_msg(res)]
            tried.append(q)
            if gold is not None:
                self.roles.append("gold")
                self.gold_ranks.append(pos)
                if pos > 1:
                    self.behaviors.add("rank_gt1")
                if it.snippets:
                    fa = fetch.args(it.entry_id(gold))
                    n = FETCH_NOTE[u].format(t=gold["term"][L], r=pos) if self.rng.random() < self.cfg["fetch_note_frac"] else ""
                    msgs += [{"role": "assistant", "content": n, "tool_calls": [call(fetch.name, fa)]},
                             self.tool_msg(fetch.call(fa))]
                    self.roles.append("gold")
                    self.behaviors.add("fetch")
                return msgs, gold, tried
            self.roles.append("probe")
            canon = [e["term"][L] for e in it.entries if q in e.get("variants", {}).get(L, [])]
            alts = [x for x in canon + MISS_REFORM.get(query, []) if x not in tried]
            if not alts or not (canon or self.more_reformulations(attempt)):
                break
            tmpl = REFORM_EMPTY[u] if res["total"] == 0 else REFORM_NOMATCH[u]
            note = self.pick(tmpl).format(q=q, q2=alts[0])
            self.behaviors.add("self_reformulate")
            q = alts[0]
        return msgs, None, tried

    # ------------------------------------------------ scenarios
    # Each returns (subset, question_type, main tools, messages), or a list of finished rows.

    def hit_single(self):
        if self.asked_internal and self.rng.random() < 0.35:
            return self.internal_hit()
        u, s, t = self.langs()
        e = self.pick(self.asked_general)
        bil = self.bilingual()
        term = e["term"][s]
        res, _ = bil.lookup(term, s, t)
        self.roles.append("gold")
        msgs = self.system(u) + [{"role": "user", "content": self.ask_term(u, s, term, t)},
                                 self.asst_call(u, [call(bil.name, bil.args(term, s, t))]),
                                 self.tool_msg(res),
                                 {"role": "assistant", "content": self.hit_text(t, term, e, s)}]
        self.ctx = {"kind": "bil", "bil": bil, "u": u, "s": s, "t": t, "term": term}
        return "hit_single", "internal", [bil], msgs

    def internal_hit(self, variant=None, exact=None, subset="internal_hit"):
        langs = sorted({L for e in self.asked_internal for L in e["definition"] if L != "en" and L in e["term"]})
        lang = self.pick(langs)
        cands = [e for e in self.asked_internal if lang in e["term"] and lang in e["definition"]]
        if variant:
            cands = [e for e in cands if e.get("variants", {}).get(lang)] or cands
        e = self.pick(cands)
        vs = e.get("variants", {}).get(lang, [])
        use_var = vs and (variant or (variant is None and self.rng.random() < 0.25))
        term = self.pick(vs) if use_var else e["term"][lang]
        it, fetch = self.new_internal(lang, exact)
        traj, found, tried = self.search_internal(it, fetch, lang, term)
        assert found is e, (term, found and found["id"])
        main = [it] + ([fetch] if fetch else [])
        if self.rng.random() < 0.5:  # both tools offered: internal jargon must go to the internal one
            main.append(self.bilingual())
        msgs = self.system(lang) + [{"role": "user", "content": self.pick(ASK[lang]).format(t=term)}] + traj + \
            [{"role": "assistant", "content": self.hit_text(lang, e["term"][lang], e, lang)}]
        self.ctx = {"kind": "int", "it": it, "fetch": fetch, "u": lang, "term": e["term"][lang]}
        return subset, "internal", main, msgs

    def exact_reform(self):
        return self.internal_hit(variant=True, exact=True, subset="exact_reform")

    def parallel(self):
        u = self.user_lang()
        bil = self.bilingual()
        k = self.rng.choice([2, 2, 3])
        terms = [e["term"][u] for e in self.rng.sample(self.asked_general, k)]
        if self.rng.random() < 0.25:
            terms[-1] = self.pick(MISSING_TERMS[u])
        ts = ", ".join(f"\"{x}\"" for x in terms[:-1]) + AND[u] + f"\"{terms[-1]}\""
        calls, results, found = [], [], {}
        for term in terms:
            calls.append(call(bil.name, bil.args(term, u, u)))
            res, e = bil.lookup(term, u, u)
            results.append(self.tool_msg(res))
            self.roles.append("gold" if e else "probe")
            found[term] = e
        msgs = self.system(u) + [{"role": "user", "content": self.pick(ASK_MANY[u]).format(ts=ts)},
                                 self.asst_call(u, calls), *results]
        lines = [MANY_INTRO[u]]
        for term in terms:
            if found[term]:
                lines.append(f"- **{term}**: " + found[term]["definition"][u])
                continue
            alt = MISS_REFORM[term][0]  # the missing one gets a rephrased lookup of its own
            note = self.pick(REFORM_EMPTY[u]).format(q=term, q2=alt)
            res, _ = bil.lookup(alt, u, u)
            msgs += [self.asst_call(u, [call(bil.name, bil.args(alt, u, u))], note), self.tool_msg(res)]
            self.roles.append("probe")
            self.behaviors.add("self_reformulate")
            lines.append(f"- **{term}**: " + self.miss_short(u, term, alt))
        msgs.append({"role": "assistant", "content": "\n".join(lines)})
        return "parallel", "internal", [bil], msgs

    def miss(self):
        if self.rng.random() < 0.5:
            lang = self.pick(["he", "ar"])
            it, fetch = self.new_internal(lang)
            term = self.pick(MISSING_TERMS[lang])
            traj, found, tried = self.search_internal(it, fetch, lang, term)
            main = [it] + ([fetch] if fetch else [])
            u = lang
        else:
            u = self.user_lang()
            bil = self.bilingual()
            term = self.pick(MISSING_TERMS[u])
            traj, found, tried = self.lookup_bilingual(bil, u, term, u, u)
            main = [bil]
        assert found is None and len(tried) > 1, term
        msgs = self.system(u) + [{"role": "user", "content": self.pick(ASK[u]).format(t=term)}] + traj + \
            [{"role": "assistant", "content": self.miss_answer(u, term, tried)}]
        return "miss", "internal", main, msgs

    def retry(self):
        u = self.pick(["he", "he", "ar", "ar", "en"])
        cands = [e for e in self.asked_general if e.get("variants", {}).get(u)]
        if not cands:
            return self.hit_single()
        e = self.pick(cands)
        variant, canon = self.pick(e["variants"][u]), e["term"][u]
        bil = self.bilingual()
        res1, _ = bil.lookup(variant, u, u)
        res2, _ = bil.lookup(canon, u, u)
        self.roles += ["probe", "gold"]
        self.behaviors.add("suggestion_retry")
        msgs = self.system(u) + [{"role": "user", "content": self.pick(ASK[u]).format(t=variant)},
                                 self.asst_call(u, [call(bil.name, bil.args(variant, u, u))]),
                                 self.tool_msg(res1),
                                 {"role": "assistant", "content": RETRY[u].format(c=canon),
                                  "tool_calls": [call(bil.name, bil.args(canon, u, u))]},
                                 self.tool_msg(res2),
                                 {"role": "assistant", "content": self.hit_text(u, canon, e, u)}]
        return "retry", "internal", [bil], msgs

    def translate(self):
        u = self.user_lang()
        s = u if self.rng.random() < 0.7 else self.pick([L for L in LANGS if L != u])
        t = self.pick([L for L in LANGS if L != s])
        e = self.pick(self.asked_general)
        bil = self.bilingual()
        term = e["term"][s]
        res, _ = bil.lookup(term, s, t)
        self.roles.append("gold")
        lang = IN_LANG[u][t]
        ans = self.pick(TRANSLATED[u]).format(lang=lang, lang_cap=lang[:1].upper() + lang[1:], x=e["term"][t],
                                              d=DOMAIN_NAMES[e["domain"]][u])
        if t == u:  # the definition came back in the user's language, so it can be quoted
            ans += " " + e["definition"][u]
        msgs = self.system(u) + [{"role": "user", "content": self.pick(ASK_TRANSLATE[u]).format(t=term, lang=lang)},
                                 self.asst_call(u, [call(bil.name, bil.args(term, s, t))]),
                                 self.tool_msg(res),
                                 {"role": "assistant", "content": ans}]
        return "translate", "internal", [bil], msgs

    def multi_turn(self):
        _, _, main, msgs = self.hit_single() if self.rng.random() < 0.7 else self.internal_hit()
        c = self.ctx
        u = c["u"]
        r = self.rng.random()
        if r < 0.3:
            q, a = self.pick(THANKS[u])
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        elif r < 0.6 and c["kind"] == "bil":
            # Same term again, explained in another language: a new call with a new target language.
            bil, term, s = c["bil"], c["term"], c["s"]
            t = self.pick([L for L in LANGS if L != c["t"]])
            res, e = bil.lookup(term, s, t)
            self.roles.append("gold")
            msgs += [{"role": "user", "content": self.pick(FOLLOWUP_EXPLAIN_IN[u]).format(lang=IN_LANG[u][t])},
                     self.asst_call(u, [call(bil.name, bil.args(term, s, t))]),
                     self.tool_msg(res),
                     {"role": "assistant", "content": self.hit_text(t, term, e, s)}]
        elif c["kind"] == "int":
            it, fetch = c["it"], c["fetch"]
            pool = [e for e in self.asked_internal if it.lang in e["term"] and it.lang in e["definition"]
                    and e["term"][it.lang] != c["term"]]
            term = self.pick(pool)["term"][it.lang] if pool and self.rng.random() < 0.8 else self.pick(MISSING_TERMS[it.lang])
            traj, e, tried = self.search_internal(it, fetch, u, term)
            ans = self.hit_text(u, e["term"][u], e, u) if e else self.miss_answer(u, term, tried)
            msgs += [{"role": "user", "content": self.pick(FOLLOWUP_NEXT[u]).format(t=term)}] + traj + \
                [{"role": "assistant", "content": ans}]
        else:
            bil, s, t = c["bil"], c["s"], c["t"]
            e = self.pick([x for x in self.asked_general if x["term"][s] != c["term"]])
            term = e["term"][s]
            res, _ = bil.lookup(term, s, t)
            self.roles.append("gold")
            msgs += [{"role": "user", "content": self.pick(FOLLOWUP_NEXT[u]).format(t=term)},
                     self.asst_call(u, [call(bil.name, bil.args(term, s, t))]), self.tool_msg(res),
                     {"role": "assistant", "content": self.hit_text(t, term, e, s)}]
        return "multi_turn", "internal", main, msgs

    def no_call_pair(self, u):
        r = self.rng.random()
        if r < 0.3:
            a, b = self.rng.randint(2, 30), self.rng.randint(2, 30)
            q, ans = self.pick(NO_CALL_ARITH[u])
            return q.format(a=a, b=b), ans.format(a=a, b=b, p=a * b, s=a + b)
        if r < 0.45:
            xs = self.rng.sample(range(1, 100), self.rng.randint(3, 5))
            q, sep = NO_CALL_SORT[u]
            return q.format(xs=sep.join(map(str, xs))), sep.join(map(str, sorted(xs))) + "."
        if r < 0.55:
            h = self.rng.randint(3, 10)
            q, ans = NO_CALL_MINUTES[u]
            return q.format(h=h), ans.format(h=h, m=60 * h)
        return self.pick(NO_CALL_FIXED[u])

    def no_call(self):
        u = self.user_lang()
        main = [self.bilingual()]
        if self.rng.random() < 0.4:
            main.append(self.new_internal(self.pick(["he", "ar"]))[0])
        if self.rng.random() < 0.3:
            main.append(gt.KBSearch.random(self.rng, self.names["kbs"], self.articles, False))
        q, a = self.no_call_pair(u)
        return "no_call", "no_call", main, self.system(u) + [{"role": "user", "content": q}, {"role": "assistant", "content": a}]

    def list_domain(self):
        u = self.user_lang()
        lt = gt.ListTool.random(self.rng, self.pool)
        dom = self.pick(sorted({e["domain"] for e in self.asked_general}))
        res = lt.call({"domain": dom, "language": u})
        self.roles.append("gold")
        d = DOMAIN_NAMES[dom][u]
        ans = LIST_INTRO[u].format(d=d) + "\n" + "\n".join(f"- {x}" for x in res["terms"])
        msgs = self.system(u) + [{"role": "user", "content": self.pick(ASK_LIST[u]).format(d=d)},
                                 self.asst_call(u, [call(lt.name, {"domain": dom, "language": u})]),
                                 self.tool_msg(res), {"role": "assistant", "content": ans}]
        return "list_domain", "internal", [lt, self.bilingual()], msgs

    def general_search(self):
        """A general-knowledge question as a pair: required policy searches, optional answers directly."""
        f = self.pick(self.kbq)
        u = f["lang"]
        snippets = self.rng.random() < self.cfg["snippet_frac"]
        kb = gt.KBSearch.random(self.rng, self.names["kbs"], self.articles, snippets)
        kbf = gt.KBFetch.random(self.rng, self.names["kbf"], self.articles) if snippets else None
        main = [kb] + ([kbf] if kbf else []) + ([self.bilingual()] if self.rng.random() < 0.5 else [])
        tools = self.tools_for(*main)
        pair_id = str(uuid.UUID(int=self.rng.getrandbits(128)))
        rows = []

        self.start_row("required")
        query = f["query"] if self.rng.random() < 0.7 else f["question"]
        res, gold, pos = kb.search(kb.args(query))
        assert gold is not None and gold["id"] == f["article"], f["qid"]
        msgs = self.system(u) + [{"role": "user", "content": f["question"]},
                                 self.asst_call(u, [call(kb.name, kb.args(query))], preamble=KB_PREAMBLE),
                                 self.tool_msg(res)]
        self.roles.append("search")
        self.gold_ranks.append(pos)
        self.behaviors.add("search_first")
        if pos > 1:
            self.behaviors.add("rank_gt1")
        if snippets:
            fa = kbf.args(kb.article_id(gold, u))
            n = KB_FETCH_NOTE[u].format(t=gold["title"][u]) if self.rng.random() < self.cfg["fetch_note_frac"] else ""
            msgs += [{"role": "assistant", "content": n, "tool_calls": [call(kbf.name, fa)]}, self.tool_msg(kbf.call(fa))]
            self.roles.append("gold")
            self.behaviors.add("fetch")
        ans = f["answer"]
        if self.rng.random() < self.cfg["kb_answer_prefix_frac"]:
            ans = KB_PREFIX[u] + (ans[:1].lower() + ans[1:] if u == "en" else ans)
        msgs.append({"role": "assistant", "content": ans})
        rows.append(self.finish("general_search", "general", main, msgs, tools=tools, pair_id=pair_id))
        rows[-1]["meta"]["qid"] = f["qid"]

        self.start_row("optional")
        msgs = self.system(u) + [{"role": "user", "content": f["question"]}, {"role": "assistant", "content": f["answer"]}]
        rows.append(self.finish("general_search", "general", main, msgs, tools=tools, pair_id=pair_id))
        rows[-1]["meta"]["qid"] = f["qid"]
        return rows

    def chain(self):
        """An internal definition names another entry; the model extracts it and looks it up (2-3 hops)."""
        starts = [e for e in self.asked_internal if e.get("refs") and all(r in self.by_id for r in e["refs"])]
        e = self.pick(starts)
        lang = other_lang(e)
        hops = [e]
        while hops[-1].get("refs") and len(hops) < 3 and hops[-1]["refs"][0] in self.by_id:
            hops.append(self.by_id[hops[-1]["refs"][0]])
        it, fetch = self.new_internal(lang)
        q = self.pick(e.get("chain_questions", {}).get(lang) or [CHAIN_GENERIC[lang].format(x=e["term"][lang])])
        vs = e.get("variants", {}).get(lang, [])
        first = self.pick(vs) if vs and self.rng.random() < 0.2 and e["term"][lang] not in q else e["term"][lang]
        msgs = self.system(lang) + [{"role": "user", "content": q}]
        traj, found, _ = self.search_internal(it, fetch, lang, first)
        assert found is e
        msgs += traj
        for prev, nxt in zip(hops, hops[1:]):
            note = self.pick(CHAIN_NOTE[lang]).format(x=prev["term"][lang], y=nxt["term"][lang])
            traj, found, _ = self.search_internal(it, fetch, lang, nxt["term"][lang], note=note)
            assert found is nxt, (e["id"], nxt["id"])
            msgs += traj
        self.behaviors.add("chain")
        ans = CHAIN_INTRO[lang] + "\n" + "\n".join(f"- **{h['term'][lang]}**: {h['definition'][lang]}" for h in hops)
        msgs.append({"role": "assistant", "content": ans})
        return "chain", "internal", [it] + ([fetch] if fetch else []), msgs


# ---------------------------------------------------------------- build

def load_distractors(path, rng, k=3000):
    pool = list(DISTRACTORS)
    if not path:
        return pool
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 20000:
                break
            if rng.random() < 0.15:
                tools = json.loads(line)["tools"]
                tools = json.loads(tools) if isinstance(tools, str) else tools
                if tools:
                    pool.append(rng.choice(tools))
            if len(pool) >= k:
                break
    return pool


def check_row(row):
    """Every call names an offered tool and passes its schema's required/enum/type checks;
    meta.call_roles has one role per call."""
    specs = {t["function"]["name"]: t["function"]["parameters"] for t in row["tools"]}
    n = 0
    for m in row["messages"]:
        for c in m.get("tool_calls", []):
            n += 1
            name, args = c["function"]["name"], c["function"]["arguments"]
            p = specs[name]
            assert all(k in args for k in p.get("required", [])), (name, args)
            for k, v in args.items():
                prop = p["properties"][k]
                assert "enum" not in prop or v in prop["enum"], (name, k, v)
                assert {"string": str, "integer": int}.get(prop.get("type"), object) is object or \
                    isinstance(v, {"string": str, "integer": int}[prop["type"]]), (name, k, v)
    assert n == len(row["meta"]["call_roles"]), (row["subset"], n, row["meta"]["call_roles"])


def finalize(row, native):
    if native:
        return row
    row["tools"] = json.dumps(row["tools"], ensure_ascii=False)
    for m in row["messages"]:
        for c in m.get("tool_calls", []):
            c["function"]["arguments"] = json.dumps(c["function"]["arguments"], ensure_ascii=False)
    return row


TERM_KEYS = {"term", "query", "word", "phrase"}


def looked_up(r):
    return {v for m in r["messages"] for c in m.get("tool_calls", [])
            for k, v in c["function"]["arguments"].items() if k in TERM_KEYS}


def build(g, n, rng, cfg, split, native):
    """Rows are drawn in sequence; a draw that would push a term past max_rows_per_term is skipped
    whole (both halves of a pair). Skipping consumes the same random numbers as keeping, so raising
    or lowering the cap leaves every other row (and its id) unchanged."""
    names, weights = zip(*cfg["scenario_weights"].items())
    cap = cfg.get("max_rows_per_term") or 0
    per_term = {}
    rows, skipped, draws = [], 0, 0
    while len(rows) < n:
        draws += 1
        if draws > 20 * n:
            raise SystemExit(f"max_rows_per_term={cap} is too low for {n} rows; raise it or add entries")
        scen = rng.choices(names, weights)[0]
        g.start_row("required" if rng.random() < cfg["required_frac"] else "optional")
        out = getattr(g, scen)()
        out = out if isinstance(out, list) else [g.finish(*out)]
        ids = [str(uuid.UUID(int=rng.getrandbits(128))) for _ in out]
        terms = [looked_up(r) for r in out]
        if cap and any(per_term.get(t, 0) + sum(t in ts for ts in terms) > cap for ts in terms for t in ts):
            skipped += 1
            continue
        for ts in terms:
            for t in ts:
                per_term[t] = per_term.get(t, 0) + 1
        for r, rid in zip(out, ids):
            check_row(r)
            rows.append(finalize({"id": rid, "source": f"glossary-synth-{split}", "subset": r["subset"],
                                  "tools": copy.deepcopy(r["tools"]), "messages": copy.deepcopy(r["messages"]),
                                  "meta": r["meta"]}, native))
    if skipped:
        print(f"{split}: skipped {skipped} draws for the per-term cap of {cap}")
    return rows


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glossary", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed_glossary.json"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--distractors", help="converted Toucan jsonl to sample extra distractor tools from")
    ap.add_argument("--config", help="JSON file overriding DEFAULT_CONFIG keys")
    ap.add_argument("--native", action="store_true", help="keep tools/arguments as objects instead of JSON strings")
    a = ap.parse_args()

    cfg = merge(DEFAULT_CONFIG, json.load(open(a.config, encoding="utf-8")) if a.config else {})
    gt.configure(**cfg["ranking"])
    rng = random.Random(a.seed)
    entries = json.load(open(a.glossary, encoding="utf-8"))
    pool = load_distractors(a.distractors, rng)
    # Held out: the ids in EVAL_IDS plus any entry marked "eval": true in the glossary file.
    held = EVAL_IDS | {e["id"] for e in entries if e.get("eval")}
    train_e = [e for e in entries if e["id"] not in held]
    eval_e = [e for e in entries if e["id"] in held]
    print(f"glossary: {len(entries)} entries, {len(eval_e)} held out for eval")
    train_kb = kb_facts.all_ids() - kb_facts.EVAL_ARTICLES
    all_names = set(gt.BILINGUAL_NAMES + gt.INTERNAL_NAMES + gt.FETCH_NAMES + gt.KB_SEARCH_NAMES + gt.KB_FETCH_NAMES)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out_dir, "glossary_config.json"), "w", encoding="utf-8"), indent=1)
    # Train tools see only train entries and articles, so no held-out definition leaks into training.
    # Eval tools see everything, exactly like the eval registry.
    # The eval split has its own random stream, so changes to the training set leave it unchanged.
    eval_rng = random.Random(a.seed + 1_000_003)
    splits = [("train", rng, Gen(rng, cfg, train_e, train_e, kb_facts.articles(train_kb), kb_facts.questions(train_kb),
                                 pool, all_names - gt.EVAL_TOOL_NAMES), a.n),
              ("eval", eval_rng, Gen(eval_rng, cfg, eval_e, entries, kb_facts.articles(),
                                     kb_facts.questions(kb_facts.EVAL_ARTICLES), pool, gt.EVAL_TOOL_NAMES), a.n_eval)]
    for split, srng, g, n in splits:
        rows = build(g, n, srng, cfg, split, a.native)
        path = os.path.join(a.out_dir, f"glossary_{split}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts = {}
        for r in rows:
            counts[r["subset"]] = counts.get(r["subset"], 0) + 1
        print(path, len(rows), dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
