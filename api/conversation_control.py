"""Short conversational replies grounded in information the app owns."""
import re


FORTUNA_NAMESAKE = 'Фортуна — древнеримская богиня удачи и судьбы.'
FORTUNA_IDENTITY = (
    'Имя помощника «Фортуна» отсылает к древнеримской богине удачи и судьбы. '
    'Вопрос «кто такая Фортуна?» может относиться к богине. '
    'Если смысл неясен, кратко объясни оба значения. '
    'Рассказывая об имени, объясни эту отсылку и не приписывай создателям выдуманные мотивы.'
)

_FORTUNA_NAME = r'[«"“]?фортун(?:а|ы|у|е|ой|ою)[»"”]?'
_ASSISTANT_NAMING = (r'(?:(?:тебя|вас|помощника|приложение)\s+(?:зовут|назвали|назван[ао]?)'
                     r'|(?:назвали|зовут)\s+(?:тебя|вас|помощника|приложение))')
_ASSISTANT_NAME_ORIGIN = re.compile(
    rf'в\s+честь\s+(?:кого|какой\s+богини)\s+(?:{_ASSISTANT_NAMING}(?:\s+{_FORTUNA_NAME})?'
    rf'|(?:назвали|она|ты)\s+{_FORTUNA_NAME})'
    rf'|почему\s+(?:{_ASSISTANT_NAMING}|ты|вы)\s+{_FORTUNA_NAME}'
    rf'|(?:откуда|почему)\s+(?:у\s+тебя\s+)?(?:имя|название)\s+{_FORTUNA_NAME}',
    re.I,
)
_FORTUNA_MEANING = re.compile(rf'(?:кто\s+такая|что\s+значит)\s+{_FORTUNA_NAME}', re.I)


def assistant_identity_reply(question):
    """Answer simple questions about the name without renaming or using files."""
    text = ' '.join(question.strip().rstrip('?!.,').split())
    text = re.sub(r'^(?:а|кстати|слушай)\s*[,，]?\s+', '', text, flags=re.I)
    if _ASSISTANT_NAME_ORIGIN.fullmatch(text):
        return 'Моё имя отсылает к Фортуне, древнеримской богине удачи и судьбы.'
    if _FORTUNA_MEANING.fullmatch(text):
        return FORTUNA_NAMESAKE + ' Моё название отсылает к ней.'
    return None


_SESSION_ANNOUNCEMENT = re.compile(
    r'\s*(?:это|начинаем)\s+(?:(?:наш|наше)\s+)?(?:нов(?:ый|ое)\s+)?'
    r'(?P<label>(?:чат|диалог|тест|испытание)\s+'
    r'(?:(?:[nн№]\s*)?\d+(?:[-.]\d+)*|«[^«»\r\n]{1,80}»|"[^"\r\n]{1,80}"))\s*[.!]*\s*', re.I)


def session_announcement_reply(question):
    """Acknowledge a complete label announcement, not a question about that label."""
    match = _SESSION_ANNOUNCEMENT.fullmatch(question)
    return f'Понял, это {match["label"]}.' if match else None
