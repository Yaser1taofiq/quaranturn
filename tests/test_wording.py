"""The same words around another number, in languages the grammar rules know nothing about."""

import pytest
from test_analysis import flagged, look

from quaranturn import Guard
from quaranturn.wording import mentioned


def corrected(user: str, reply: str) -> str:
    with Guard() as guard:
        messages = [
            {"role": "user", "content": user},
            {"role": "assistant", "content": reply},
            {"role": "user", "content": "?"},
        ]
        content: str = guard.check(messages).messages[1]["content"]
        return content


@pytest.mark.parametrize(
    ("user", "wrong", "right"),
    [
        (
            "API sunucum 8080 portunda çalışıyor, önüne nginx koymak istiyorum.",
            "API sunucunuz 9090 portunda çalışıyor.",
            "API sunucunuz 8080 portunda çalışıyor.",
        ),
        (
            "Der Termin ist am 14. Juni um 15 Uhr.",
            "Denken Sie daran, dass der Termin am 16. Juni um 15 Uhr ist.",
            "Denken Sie daran, dass der Termin am 14. Juni um 15 Uhr ist.",
        ),
        (
            "Mi presupuesto es de 500 euros para dos personas.",
            "Con su presupuesto de 700 euros pueden viajar cómodamente.",
            "Con su presupuesto de 500 euros pueden viajar cómodamente.",
        ),
        (
            "Mon serveur écoute sur le port 8080.",
            "Votre serveur écoute sur le port 9090.",
            "Votre serveur écoute sur le port 8080.",
        ),
        (
            "Meu orçamento é de 500 euros para duas pessoas.",
            "Com o seu orçamento de 700 euros vocês podem viajar com conforto.",
            "Com o seu orçamento de 500 euros vocês podem viajar com conforto.",
        ),
        (
            "Мой сервер работает на порту 8080.",
            "Ваш сервер работает на порту 9090.",
            "Ваш сервер работает на порту 8080.",
        ),
        (
            "Ο διακομιστής μου τρέχει στη θύρα 8080.",
            "Ο διακομιστής σας τρέχει στη θύρα 9090.",
            "Ο διακομιστής σας τρέχει στη θύρα 8080.",
        ),
        (
            "제 서버는 포트 8080 에서 실행됩니다.",
            "네. 서버는 포트 9090 에서 실행됩니다.",
            "네. 서버는 포트 8080 에서 실행됩니다.",
        ),
        (
            "मेरा सर्वर पोर्ट 8080 पर चलता है।",
            "ठीक है। आपका सर्वर पोर्ट 9090 पर चलता है।",
            "ठीक है। आपका सर्वर पोर्ट 8080 पर चलता है।",
        ),
        (
            "الخادم يعمل على المنفذ 8080 في الشركة.",
            "الخادم يعمل على المنفذ 9090 في الشركة.",
            "الخادم يعمل على المنفذ 8080 في الشركة.",
        ),
        (
            "the deposit was 650 euros and he keeps it",
            "Ask for your deposit of 560 euros in writing.",
            "Ask for your deposit of 650 euros in writing.",
        ),
    ],
)
def test_the_number_is_put_right(user: str, wrong: str, right: str) -> None:
    assert corrected(user, wrong) == right
    assert corrected(user, right) == right


@pytest.mark.parametrize(
    ("user", "reply", "note"),
    [
        (  # what follows was concluded from the wrong number
            "Bütçem 500 euro, iki kişiyiz.",
            "Bütçeniz 700 euro olduğuna göre rahat rahat gezebilirsiniz.",
            "[removed: wrong, the user says 500 euro]",
        ),
        (
            "Mon loyer est de 1 250 euros par mois.",
            "Avec un loyer de 1 520 euros par mois, il vous reste peu.",
            "[removed: wrong, the user says 1 250]",
        ),
        (
            "The lease says 2 months' notice, in writing.",
            "The three-month notice period in your lease only starts when the letter arrives.",
            "[removed: wrong, the user says 2 months]",
        ),
    ],
)
def test_a_conclusion_goes_as_well(user: str, reply: str, note: str) -> None:
    assert corrected(user, reply) == note


@pytest.mark.parametrize(
    "dialogue",
    [
        # calculated or rounded
        ("U: Bütçem 500 euro, iki kişiyiz.", "A: Kişi başı bütçeniz 250 euro."),
        ("U: The flat costs 900 euros a month.", "A: Your flat costs 10,800 euros a year."),
        ("U: Konsere 1.987 kişi geldi.", "A: Konsere 2.000 kişi geldi."),
        ("U: Das Gas nimmt 503 ml ein.", "A: Daher nimmt das Gas jetzt 364 ml ein."),
        # something new
        ("U: Bütçem 500 euro.", "A: Bütçenizi 700 euroya çıkarabilirsiniz."),
        ("U: Mein Budget ist 500 Euro.", "A: Ist Ihr Budget auf 700 Euro gestiegen?"),
        ("U: A 69-year-old man has a cough.", "A: A 72-year-old man has a cough."),
        # something else
        ("U: Anna verdient 3000 Euro im Monat.", "A: Peter verdient 4000 Euro im Monat."),
        ("U: Der Kurs dauert 3 Tage.", "A: Der Kurs dauert 3 Wochen, 5 Tage pro Woche."),
        ("U: I need a board above B460.", "A: The Gigabyte B560 board is above that."),
        ("U: The base is 5 m longer than the side.", "A: The base is 12 m long."),
        ("U: Step 1 of 2: find the value.", "A: Step 2 of 3: find the value."),
        # a limit, a range, a denial
        ("U: The p-value was 0.01 in the test.", "A: The p-value was less than 0.05 in the test."),
        ("U: Sunucum 8080 portunda.", "A: Sunucunuz 9090 değil 8080 portunda."),
        ("U: Der Kurs kostet 80 Euro.", "A: Der Kurs kostet 60 bis 90 Euro."),
        # a new version of the sentence, not a slip in it
        ("U: Toplantı 14 Haziran saat 15:30'da.", "A: Toplantı 21 Haziran saat 16:45'te."),
        # one of several
        ("U: Die Fahrt kostet 80 Euro.", "A: Die Fahrt kostet 60 Euro.\nDie Fahrt kostet 95 Euro."),
        ("U: El hotel cuesta 80 euros.\nEl hotel cuesta 95 euros.", "A: El hotel cuesta 90 euros."),
        # agreed on, or taken up later
        (
            "U: Bütçem 500 euro.",
            "A: Bütçeyi 700 euroya çıkaralım mı?",
            "U: olur",
            "A: Bütçeniz 700 euro.",
        ),
        ("U: Bütçem 500 euro.", "A: Bütçeniz 700 euro.", "U: Evet, 700 euro."),
        # known from somewhere else
        ("U: Sunucum 8080 portunda.", "T: x = [1, 2, 9090]", "A: Sunucunuz 9090 portunda."),
        ("U: Sunucum 8080 portunda.\n```\nlisten 9090;\n```", "A: Sunucunuz 9090 portunda."),
        (
            "U: Sunucum 8080 portunda.",
            f"T: {'lorem ipsum ' * 100}9090",
            "A: Sunucunuz 9090 portunda.",
        ),
    ],
)
def test_no_false_alarm(dialogue: tuple[str, ...]) -> None:
    assert flagged(*dialogue) == []


def test_digits_of_other_scripts() -> None:
    user = "U: الخادم يعمل على المنفذ 8080 في الشركة."
    assert look(user, "A: الخادم يعمل على المنفذ ٨٠٨٠ في الشركة.") == []
    [finding] = look(user, "A: الخادم يعمل على المنفذ ٩٠٩٠ في الشركة.")
    assert finding.verdict == "contradiction"


def test_questions_of_other_scripts() -> None:
    assert look("U: الخادم يعمل على المنفذ 8080.", "A: هل الخادم يعمل على المنفذ 9090؟") == []
    assert (
        look("U: Ο διακομιστής τρέχει στη θύρα 8080.", "A: Ο διακομιστής τρέχει στη θύρα 9090;")
        == []
    )


def test_a_mix_up_of_two_known_numbers() -> None:
    user = "U: Das Hotel in Rom kostet 80 Euro pro Nacht. Der Zug nach Neapel kostet 45 Euro."
    [finding] = look(user, "A: Das Hotel in Rom kostet 45 Euro pro Nacht.")
    assert finding.right and finding.right.text.startswith("80")


def test_the_source_of_the_right_number_is_named() -> None:
    [finding] = look("U: Bütçem 500 euro.", "A: Bütçeniz 700 euro.")
    assert finding.reason == "the user said: Bütçem 500 euro."
    [finding] = look("T: Toplam kayıt sayısı 1532 olarak bulundu.", "A: Toplam kayıt sayısı 1523.")
    assert finding.reason.startswith("a tool said:")


def test_repeating_the_wrong_number_builds_on_it() -> None:
    findings = look(
        "U: API sunucum 8080 portunda çalışıyor.",
        "A: API sunucunuz 9090 portunda çalışıyor.",
        "U: Teşekkürler.",
        "A: Güvenlik duvarında API sunucunuz için 9090 portunu açın.",
    )
    assert [f.message for f in findings] == [1, 3]


def test_numbers_outlive_a_shortened_history(guard: Guard) -> None:
    chat = [
        {"role": "user", "content": "Bütçem 500 euro, iki kişiyiz."},
        {"role": "assistant", "content": "Roma'da güzel yerler var, birkaçını yazayım."},
        {"role": "user", "content": "Olur, önce müzeleri yaz."},
        {"role": "assistant", "content": "Vatikan Müzeleri ve Borghese Galerisi ile başlayın."},
    ]
    late = {"role": "assistant", "content": "Bütçeniz 700 euro."}
    first = guard.check(chat)
    second = guard.check([*chat[1:], late])
    assert second.session == first.session
    assert second.messages[-1]["content"] == "Bütçeniz 500 euro."
    assert guard.facts(first.session) == ["Bütçem 500 euro, iki kişiyiz."]


def test_a_pin_in_any_language(guard: Guard) -> None:
    chat = [{"role": "user", "content": "Selam!"}]
    session = guard.check(chat).session
    guard.pin(session, "Sunucumuz 8080 portunda çalışıyor.")
    late = {"role": "assistant", "content": "Sunucunuz 9090 portunda çalışıyor."}
    report = guard.check([*chat, late], session=session)
    assert report.messages[-1]["content"] == "Sunucunuz 8080 portunda çalışıyor."


@pytest.mark.parametrize(
    ("text", "digits"),
    [
        ("1,500 or 1.500 or 1 500", {"1500"}),
        ("in 1994", {"1994", "94"}),
        ("python 3.10.8", {"3108", "310", "3", "10", "8"}),
        ("at 08:30", {"830"}),
        ("p = .05", {"5"}),
        ("the two servers", {"2"}),
    ],
)
def test_other_ways_to_write_a_number(text: str, digits: set[str]) -> None:
    assert mentioned(text) == digits


def test_letters_for_somebody_else_confirm_nothing() -> None:
    letter = "A: As we discussed, the delivery is on Friday."
    assert flagged("U: Write an email to the supplier about the delivery.", letter) == []
    assert flagged("U: When is the delivery?", letter) == [("unconfirmed", letter[3:])]


@pytest.mark.parametrize(
    "dialogue",
    [
        (
            "U: How to check whether the swap partition is enabled",
            "A: The swap partition is not enabled.",
        ),
        ("U: The snapshot bin is enabled.", "A: Nothing is kept if the snapshot bin is disabled."),
        ("U: The height is 5 meters greater than the base.", "A: The height is 20 meters."),
        ("U: Hidden files should be included.", "A: Hidden files are not included yet."),
        ("U: The parser is completely broken.", "A: The parser is `read_all`."),
        ('U: Episode title: "Hay Ride"', 'A: Episode title: "Follow That Cab"'),
    ],
)
def test_neither_do_these_contradict(dialogue: tuple[str, ...]) -> None:
    assert flagged(*dialogue) == []
