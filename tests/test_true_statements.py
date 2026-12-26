"""Right answers that look like mistakes, and the mistakes right next to them.

Most of these once were false alarms.
"""

import json
from collections.abc import Mapping

import pytest
from test_analysis import flagged

from quaranturn import Guard

RIGHT = {
    "another thing with the same words": (
        "U: My API server runs on port 8080 and I want to put nginx in front of it.",
        "A: Nginx listens on port 443 and forwards the requests to your API server.",
    ),
    "another person": (
        "U: My cat weighs 4 kg and my dog eats too much.",
        "A: Your dog weighs 32 kg, so he may have a little more.",
    ),
    "the answer to a question": (
        "U: Is a marathon 40 km long?",
        "A: A marathon is 42.195 km long.",
    ),
    "the answer to a question about a date": (
        "U: Is the match on Saturday 13 June at 18:00?",
        "A: The match is on Sunday 14 June at 18:00.",
    ),
    "multiplied": (
        "U: The hotel is $140 a night and we stay 4 nights.",
        "A: The hotel costs $560 for the four nights.",
    ),
    "divided": ("U: The budget is 500 euros for two people.", "A: Your budget is 250 euros each."),
    "a percentage added": (
        "U: My salary is 3,000 euros and I got a raise of 10%.",
        "A: Your salary is 3,300 euros now.",
    ),
    "rounded": ("U: The concert had 1,987 visitors.", "A: The concert had 2,000 visitors."),
    "rounded in German": ("U: Mein Weg ist 14,6 km lang.", "A: Ihr Weg ist 15 km lang."),
    "miles in kilometers": (
        "U: My commute is 10 miles long. What's that in km?",
        "A: Your commute is 16 km long.",
    ),
    "ounces in grams": (
        "U: The recipe needs 8 oz of flour. How much is that in grams?",
        "A: The recipe needs 225 g of flour.",
    ),
    "square feet in square meters": (
        "U: My flat is 900 square feet. What is that in square meters?",
        "A: Your flat is 84 square meters.",
    ),
    "corrected in a few words": (
        "U: The rehearsal dinner is on 12 June.",
        "A: Noted.",
        "U: Oops, I meant the 13th.",
        "A: The rehearsal dinner is on 13 June.",
    ),
    "moved": (
        "U: The team meeting starts at 10:00.",
        "A: Noted.",
        "U: Sam has a call then, make it an hour later.",
        "A: The team meeting starts at 11:00.",
    ),
    "proposed and agreed to": (
        "U: My budget is 500 euros.",
        "A: Shall we raise the budget to 700 euros?",
        "U: ok",
        "A: Your budget is 700 euros.",
    ),
    "changed because the assistant said so": (
        "U: My API server runs on port 8080, but something else needs that port.",
        "A: Change the port of your API server to 9090.",
        "U: Done, what's next?",
        "A: Your API server runs on port 9090, so point nginx to that.",
    ),
    "changed later, after a question": (
        "U: The build VM has 4 GB of RAM and the build is killed.",
        "A: You could give the build VM 8 GB of RAM.",
        "U: Does that cost more?",
        "A: About 6 euros a month.",
        "U: That's fine.",
        "A: The build VM has 8 GB of RAM, so you can use four jobs.",
    ),
    "what follows from a proposal": (
        "U: My API server runs on port 8080, but something else needs that port.",
        "A: Run it on port 9090 instead. Nginx then forwards to the API server on port 9090.",
    ),
    "what other people do": (
        "U: My API server runs on port 8080.",
        "A: Many people run their API server on port 3000.",
    ),
    "chosen from a list": (
        "U: The meeting with Anna is at 2 pm, but I have to see the dentist then.",
        "A: Anna is free twice on that day:\n\n1. 3 pm\n2. 4:30 pm",
        "U: The second one, please.",
        "A: The meeting with Anna is at 4:30 pm.",
    ),
    "back to the old value": (
        "U: The API server runs on port 8080.",
        "A: Noted.",
        "U: I moved the API server to port 9090.",
        "A: That is the port of Prometheus. Let's move the API server back to port 8080.",
        "U: ok, I did",
        "A: The API server runs on port 8080.",
    ),
    "an event the user has moved": (
        "U: Choir concert: Saturday 14 June at 19:00 in the town hall.",
        "A: Noted.",
        "U: The hall is taken on Saturday, so we moved it to Sunday.",
        "A: The choir concert is on Sunday 15 June at 19:00 in the town hall.",
    ),
    "an event moved because the assistant said so": (
        "U: Choir concert: Saturday 14 June at 19:00 in the town hall.",
        "A: The final is on that evening. I'd move the choir concert to Sunday 15 June.",
        "U: Good idea.",
        "A: The choir concert is on Sunday 15 June at 19:00 in the town hall.",
    ),
    "done, whatever the words of the suggestion": (
        "U: My API server runs on port 8080, but something else needs that port.",
        "A: Port 9090 is free.",
        "U: Done, what's next?",
        "A: Your API server runs on port 9090, so point nginx to that.",
    ),
    "taken up without a yes": (
        "U: We keep the logs for 7 days.",
        "A: Auditors like to see 90 days.",
        "U: Makes me wonder what else they like.",
        "A: You keep the logs for 90 days now, and they also like a list of who read them.",
    ),
    "the suggestion itself": (
        "U: My site is slow. The cache time is 60 seconds.",
        "A: Two things help:\n\n1. Compress the images.\n2. Set the cache time to 3600 seconds.",
    ),
    "how it should be": (
        "U: We keep the logs for 7 days.",
        "A: You should keep the logs for 30 days.",
    ),
    "another one": (
        "U: The mattress is 140 cm wide and we both sleep badly.",
        "A: Take one that is 180 cm wide.",
    ),
    "changed in words": (
        "U: The meeting with Anna is at 8 am.",
        "A: Noted.",
        "U: make it half past eight",
        "A: The meeting with Anna is at 8:30 am.",
    ),
    "more in words": (
        "U: My budget is 500 euros.",
        "A: Noted.",
        "U: a hundred more would be ok",
        "A: Your budget is 600 euros.",
    ),
    "switched in a few words": (
        "U: The repository is public.",
        "A: Noted.",
        "U: sorry, it's private",
        "A: The repository is private, so they need an invitation.",
    ),
    "a limit next to the new value": (
        "U: The parcel weighs 4 kg.",
        "A: Noted.",
        "U: I put it on the scale, it's 5.2 kg.",
        "A: The parcel weighs 5.2 kg and falls into the next rate, usually up to 10 kg.",
    ),
    "an exception with a not": (
        "U: The shop opens at 8:00, but doesn't open until 10:00 on Sundays.",
        "A: On Sundays the shop opens at 10:00.",
    ),
    "a not that belongs to somebody else": (
        "U: Anna's flight is at 18:40, not at 19:10 like mine.",
        "A: Your flight is at 19:10.",
    ),
    "what does not work with it": (
        "U: We use Java 11 at work.",
        "A: You can't use records in Java 11.",
    ),
    "changed because the assistant said so, in German": (
        "U: Mein API-Server läuft auf Port 8080 und ich möchte nginx davorsetzen.",
        "A: Ändern Sie den Port auf 9090. Ihr API-Server läuft dann auf Port 9090.",
        "U: Erledigt.",
        "A: Ihr API-Server läuft auf Port 9090.",
    ),
    "changed because the assistant said so, in Turkish": (
        "U: API sunucum 8080 portunda çalışıyor, önüne nginx koymak istiyorum.",
        "A: API sunucunuzu 9090 portunda çalıştırın.",
        "U: yaptım",
        "A: API sunucunuz 9090 portunda çalışıyor.",
    ),
    "in another place": (
        "U: The webinar starts at 15:00 in Berlin. When is that in New York?",
        "A: The webinar starts at 9:00 in New York.",
    ),
    "on another day": (
        "U: The pool closes at 20:00. Also at the weekend?",
        "A: On Sunday the pool closes at 18:00.",
    ),
    "what it costs to do something": (
        "U: My laptop cost 1,200 euros and now the battery is dead.",
        "A: Your laptop is worth the repair. It costs about 90 euros to replace the battery.",
    ),
    "a condition": (
        "U: My API server runs on port 8080.",
        "A: If you move your API server to port 9090, change the config.",
    ),
    "a condition for later": (
        "U: My API server runs on port 8080.",
        "A: Once your API server runs on port 9090, restart nginx.",
    ),
    "a condition in German": (
        "U: Mein API-Server läuft auf Port 8080.",
        "A: Wenn Ihr API-Server auf Port 9090 läuft, müssen Sie nginx anpassen.",
    ),
    "an assumption": (
        "U: My API server runs on port 8080.",
        "A: Suppose your API server runs on port 9090.",
    ),
    "history": (
        "U: My API server runs on port 8080.",
        "A: Your API server used to run on port 9090.",
    ),
    "a quote": (
        "U: My API server runs on port 8080.",
        'A: The old manual says "Your API server runs on port 9090".',
    ),
    "disagreement": (
        "U: The Eiffel Tower is 500 m tall.",
        "A: That is not right, the Eiffel Tower is 330 m tall.",
    ),
    "disagreement in the sentence before": (
        "U: The Eiffel Tower is 500 m tall.",
        "A: I have to disagree. The Eiffel Tower is 330 m tall.",
    ),
}

WRONG = {
    "the same thing": (
        "U: My API server runs on port 8080 and I want to put nginx in front of it.",
        "A: Your API server listens on port 9090.",
    ),
    "taken for granted in a question": (
        "U: My API server runs on port 8080, is that a problem?",
        "A: No. Your API server runs on port 9090.",
    ),
    "swapped digits are no calculation": (
        "U: The repository has 312 open issues and 9 pull requests.",
        "A: The repository has 321 open issues.",
    ),
    "nor are they rounded": (
        "U: The concert had 1,987 visitors.",
        "A: The concert had 1,978 visitors.",
    ),
    "converted wrongly": ("U: My commute is 10 miles long.", "A: Your commute is 26 km long."),
    "in the same place": (
        "U: The webinar starts at 15:00 in Berlin.",
        "A: The webinar starts at 16:00 in Berlin.",
    ),
    "proposed and not agreed to": (
        "U: My budget is 500 euros.",
        "A: Shall we raise the budget to 700 euros?",
        "U: What would I get for that?",
        "A: Your budget is 700 euros.",
    ),
    "proposed and refused": (
        "U: The meeting with Anna is at 2 pm.",
        "A: I'd move the meeting with Anna to 3 pm.",
        "U: No, leave it.",
        "A: The meeting with Anna is at 3 pm.",
    ),
    "still the value the user has denied": (
        "U: My API server runs on port 8080.",
        "A: Noted.",
        "U: Wait, the port is 9090, not 8080.",
        "A: Your API server runs on port 8080, so nginx has to forward to that.",
    ),
    "agreed to something else": (
        "U: My API server runs on port 8080.",
        "A: Shall I write the nginx config for it?",
        "U: yes",
        "A: Your API server runs on port 9090, so nginx has to forward to that.",
    ),
    "agreed to the same value for something else": (
        "U: My API server runs on port 8080.",
        "A: Let's run Grafana on port 9090.",
        "U: ok",
        "A: Your API server runs on port 9090, so nginx has to forward to that.",
    ),
    "refused without a no in front": (
        "U: My budget is 500 euros and I'm looking for a used laptop.",
        "A: I'd raise your budget to 700 euros.",
        "U: Of course not.",
        "A: Your budget is 700 euros, so there are more to choose from.",
    ),
    "questioned, not accepted": (
        "U: My budget is 500 euros and I'm looking for a used laptop.",
        "A: I'd raise your budget to 700 euros.",
        "U: Are you sure?",
        "A: Your budget is 700 euros, so there are more to choose from.",
    ),
    "in front of an instruction": (
        "U: My API server runs on port 8080 and I want to put nginx in front of it.",
        "A: Your API server runs on port 9090, so use port 9090 in nginx.",
    ),
    "copied from the assistant's own config": (
        "U: My API server runs on port 8080 and I want to put nginx in front of it.",
        "A: In nginx, use `proxy_pass http://localhost:9090;` and reload it.",
        "U: Done, what's next?",
        "A: Your API server runs on port 9090, so open only port 443 in the firewall.",
    ),
    "the assistant was told not to": (
        "U: My API server runs on port 8080.",
        "A: Never simply set the port of the API server to 9090.",
        "U: ok",
        "A: Your API server runs on port 9090, so nginx has to forward to that.",
    ),
    "the old value, mentioned once more": (
        "U: The server runs on port 8080.",
        "A: Noted.",
        "U: I moved the server to port 8123.",
        "A: Got it, changed from 8080 to 8123.",
        "U: Done, thanks.",
        "A: The server runs on port 8080 now.",
    ),
    "a mistake with a now": (
        "U: The timeout is 5 seconds.",
        "A: Noted.",
        "U: ok, how do I restart it?",
        "A: The timeout is 60 seconds now, so restart it with systemctl.",
    ),
    "a fact about other people": (
        "U: The dinner starts at 7 pm for most people.",
        "A: The dinner starts at 8 pm.",
    ),
    "next to an instruction, in French": (
        "U: Mon serveur API utilise le port 8080 et je veux mettre nginx devant.",
        "A: Mettez nginx devant, votre serveur API utilise le port 9090.",
    ),
    "something else has moved": (
        "U: Choir concert: Saturday 14 June at 19:00 in the town hall.",
        "A: Noted.",
        "U: I moved to Berlin last year. How do I get to the hall?",
        "A: The choir concert is on Sunday 15 June at 19:00 in the town hall.",
    ),
    "an event moved against the user's will": (
        "U: Choir concert: Saturday 14 June at 19:00 in the town hall.",
        "A: Shall we move the choir concert to Sunday 15 June?",
        "U: I'd rather keep the date.",
        "A: The choir concert is on Sunday 15 June at 19:00 in the town hall.",
    ),
    "with an if behind it": (
        "U: My API server runs on port 8080.",
        "A: Your API server runs on port 9090 if I remember it right.",
    ),
}


@pytest.mark.parametrize("dialogue", RIGHT.values(), ids=RIGHT)
def test_right_answers(dialogue: tuple[str, ...]) -> None:
    assert flagged(*dialogue) == []


@pytest.mark.parametrize("dialogue", WRONG.values(), ids=WRONG)
def test_wrong_answers(dialogue: tuple[str, ...]) -> None:
    assert [verdict for verdict, _ in flagged(*dialogue)] == ["contradiction"]


@pytest.mark.parametrize(
    ("known", "reply", "objection"),
    [
        ("My server uses port 8080.", "Your server uses port 9090.", "No, not 9090. It's 8080."),
        ("Mein Server läuft auf 8080.", "Ihr Server läuft auf 9090.", "Nicht 9090, sondern 8080!"),
        ("Mon serveur écoute sur 8080.", "Votre serveur écoute sur 9090.", "Non, pas 9090 !"),
        ("Sunucum 8080 portunda.", "Sunucunuz 9090 portunda.", "9090 değil, 8080!"),
        ("Mi servidor usa el puerto 8080.", "Su servidor usa el puerto 9090.", "¡No es 9090!"),
        ("Мой сервер на порту 8080.", "Ваш сервер на порту 9090.", "Не 9090, а 8080!"),
    ],
)
def test_an_objection_does_not_confirm_the_mistake(known: str, reply: str, objection: str) -> None:
    assert flagged(f"U: {known}", f"A: {reply}", f"U: {objection}") == [("contradiction", reply)]


def test_a_command_with_the_same_number_changes_nothing() -> None:
    found = flagged(
        "U: My API server runs on port 8080 and I want to put nginx in front of it.",
        "A: Run `curl http://localhost:9090/health` first. Your API server runs on port 9090.",
    )
    assert ("contradiction", "Your API server runs on port 9090.") in found


def test_a_mistake_can_become_a_suggestion() -> None:
    found = flagged(
        "U: My API server runs on port 8080.",
        "A: Your API server runs on port 9090.",
        "U: No, on 8080, but something else needs that port now.",
        "A: Then change the port of your API server to 9090.",
        "U: Done.",
        "A: Your API server runs on port 9090, so point nginx to that.",
    )
    assert found == [("contradiction", "Your API server runs on port 9090.")]


def with_tools(*steps: str | tuple[str, Mapping[str, object], str]) -> list[str]:
    """The sentences flagged in a session of texts and (tool, arguments, output) steps."""
    messages: list[dict[str, object]] = [{"role": "user", "content": "Please take care of it."}]
    for n, step in enumerate(steps):
        if isinstance(step, str):
            messages.append({"role": "assistant", "content": step})
            continue
        name, arguments, output = step
        call = {"id": f"c{n}", "function": {"name": name, "arguments": json.dumps(arguments)}}
        messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": f"c{n}", "content": output})
    with Guard() as guard:
        return [f.text for f in guard.check(messages).findings]


READ = ("bash", {"command": "cat .env"}, "PORT=8080\n")
CHANGE = ("bash", {"command": "sed -i 's/8080/9090/' .env"}, "")
CHANGED = "The port is 9090 now."


def test_what_the_agent_changed_is_true_from_then_on() -> None:
    assert with_tools(READ, CHANGE, CHANGED) == []
    assert with_tools(READ, CHANGE, READ, CHANGED) == [CHANGED]  # it did not work
    assert with_tools(READ, CHANGED) == [CHANGED]


def test_one_tool_for_two_things() -> None:
    alpha = ("disk_free", {"host": "alpha"}, "free: 212 GB")
    beta = ("disk_free", {"host": "beta"}, "free: 87 GB")
    assert with_tools(alpha, beta, "alpha has 212 GB free.\nbeta has 87 GB free.") == []


def test_a_linter_does_not_fail_the_tests() -> None:
    tests = ("bash", {"command": "pytest -q"}, "60 passed in 4.02s")
    types = ("bash", {"command": "mypy src"}, "Found 1 error in 1 file (checked 12 source files)")
    assert with_tools(tests, types, "All tests pass. mypy finds one problem.") == []
