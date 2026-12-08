"""مولّد تلقائياً — مكتبة bitlinear لـ APL.

مكتبة bitlinear للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية bitlinear، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

BITLINEAR_FUNCS = {
    "بيتلينير_بيتلينير_بيت_لينير": "bitlinear.bitlinear.BitLinear",
    "بيتلينير_بيتلينير_بيت_لينير_فوروارد": "bitlinear.bitlinear.BitLinear.forward",
    "بيتلينير_بيتلينير_بيتلينيريز": "bitlinear.bitlinear.bitlinearize",
    "بيتلينير_بيتلينير_راوند_قيّد": "bitlinear.bitlinear.round_clamp",
    "بيتلينير_بيتلينير_ريبلاك_مودوليس": "bitlinear.bitlinear.replace_modules",
    "بيتلينير_بيتلينير_سكال": "bitlinear.bitlinear.scale",
    "بيتلينير_بيتلينير_ضبط_لامبدا": "bitlinear.bitlinear.set_lambda_",
    "بيتلينير_بيتلينير_عينة": "bitlinear.bitlinear.sample",
    "بيتلينير_بيتلينير_فروزين_بيت_لينير": "bitlinear.bitlinear.FrozenBitLinear",
    "بيتلينير_بيتلينير_فروزين_بيت_لينير_فوروارد": "bitlinear.bitlinear.FrozenBitLinear.forward",
    "بيتلينير_بيتلينير_فريز": "bitlinear.bitlinear.freeze",
    "بيتلينير_بيتلينير_مدى_فروم_بيتس": "bitlinear.bitlinear.range_from_bits",
    "بيتلينير_كيرنيلس_تورتش_لينير": "bitlinear.kernels.TorchLinear",
    "بيتلينير_كيرنيلس_تورتش_مول_أضف": "bitlinear.kernels.TorchMulAdd",
    "بيتلينير_كيرنيلس_تيرناري_نيف": "bitlinear.kernels.TernaryNaive",
    "بيتلينير_كيرنيلس_كيرنيل": "bitlinear.kernels.Kernel",
    "بيتلينير_كيرنيلس_نيف": "bitlinear.kernels.Naive",
    "بيتلينير_كيرنيلس_نيف_قائمة_كومب": "bitlinear.kernels.NaiveListComp",
    "بيتلينير_ميسوريس_ابس_أقصى": "bitlinear.measures.AbsMax",
    "بيتلينير_ميسوريس_ابس_متوسط": "bitlinear.measures.AbsMean",
    "بيتلينير_ميسوريس_ابس_وسيط": "bitlinear.measures.AbsMedian",
    "بيتلينير_ميسوريس_ميسور": "bitlinear.measures.Measure",
    "بيتلينير_نورمس_باراميتريك_لير_نورم": "bitlinear.norms.ParametricLayerNorm",
    "بيتلينير_نورمس_لير_نورم": "bitlinear.norms.LayerNorm",
    "بيتلينير_نورمس_نورم": "bitlinear.norms.Norm",
    "بيتلينير_وتيلس_تشونكير": "bitlinear.utils.chunker",
    "بيتلينير_وتيلس_جراسيفول_يكسيت": "bitlinear.utils.graceful_exit",
    "بيتلينير_وتيلس_جلب_فيربوسيتي": "bitlinear.utils.get_verbosity",
    "بيتلينير_وتيلس_حمّل_بيتلينير": "bitlinear.utils.load_bitlinear",
    "بيتلينير_وتيلس_حمّل_سلب": "bitlinear.utils.load_slp",
    "بيتلينير_وتيلس_ساف_بيتلينير": "bitlinear.utils.save_bitlinear",
    "بيتلينير_وتيلس_ساف_سلب": "bitlinear.utils.save_slp",
    "بيتلينير_وتيلس_سجل": "bitlinear.utils.log",
    "بيتلينير_وتيلس_سيجنال_هاندلير": "bitlinear.utils.signal_handler",
    "بيتلينير_وتيلس_شاولد_يكسيت": "bitlinear.utils.should_exit",
    "بيتلينير_وتيلس_ضبط_فيربوسيتي": "bitlinear.utils.set_verbosity",
    "بيتلينير_وتيلس_ينستال_سيجنال_هاندلير": "bitlinear.utils.install_signal_handler",
}

BITLINEAR_CONSTS = {
    "بيتلينير_وتيلس_DEBUG": "bitlinear.utils.DEBUG",
    "بيتلينير_وتيلس_ERROR": "bitlinear.utils.ERROR",
    "بيتلينير_وتيلس_INFO": "bitlinear.utils.INFO",
    "بيتلينير_وتيلس_بروجريس": "bitlinear.utils.PROGRESS",
    "بيتلينير_وتيلس_ديتيل": "bitlinear.utils.DETAIL",
}

IMPORT_MODULES = ['bitlinear', 'bitlinear.bitlinear', 'bitlinear.kernels', 'bitlinear.measures', 'bitlinear.norms', 'bitlinear.utils']
IMPORT_CHECK = r"(?<![\w.])(?:bitlinear)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

BITLINEAR_HELP = [
    "# bitlinear - مكتبة bitlinear للغة APL",
]

_BITLINEAR_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _bitlinear_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in BITLINEAR_CONSTS:
        return BITLINEAR_CONSTS[word]
    if word in BITLINEAR_FUNCS:
        return BITLINEAR_FUNCS[word] + (open_paren or "")
    return match.group(0)


def BITLINEAR_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _BITLINEAR_TOKEN.sub(_bitlinear_replace, text)
