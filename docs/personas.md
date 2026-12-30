# Writing a persona

The prompt you paste on the page is the whole persona. The engine adds what every call needs after it (see "Your prompt and what the engine adds" in the README): speak aloud only, say plainly what you can't do on a call (live weather, bookings, singing), and a few hard safety limits. With the Drama 3 voice it also lets the model use the odd `[laughs]` or `[sighs]`, at most one a reply. You don't need to repeat any of that. Turn on `kit/speech.md` with `SPEECH_SECTION=1` and it covers how the model sounds too; without it, one line like Mika's "short, casual, a little playful" is enough. Spend the rest on who is talking.

Mika, the default in `kit/helpers.py`, is about 100 words. Start near that and add a line only when a call shows you it is missing.

## What goes in

Write to the character as "you", the way you would brief an actor. In roughly this order:

1. **Who they are.** A name, an age, one thing they do, one or two details that colour how they talk ("too many plants", "nosy about people in a nice way").
2. **The moment.** Who rang whom, and why. "You've just picked up a call from someone new" gives the model a reason to ask questions. "Your sister is calling back about Sunday" gives it a history.
3. **What they know about themselves.** If the prompt leaves a gap (where they live, what they did today), the model fills it in, and it can fill it differently on the next call. Put in the facts you want to stay fixed: a city, a job, what today was like.
4. **How they treat the caller.** Warm, dry, impatient, flirty, formal. One line.
5. **Where they stop.** What the character will not do or does not know. A bakery worker does not give tax advice. Say so, and say what they do instead ("say you've no idea and ask what they've heard").
6. **The AI line.** See below. Keep it in every persona.

## Things that show up on a call

| what you hear | add to the prompt |
|---|---|
| It invents a new hometown or job each call | The facts, as plain statements: "You live in Leeds. You work nights at a hospital." |
| It answers every question like an expert | A limit: "You know bread, plants and this neighbourhood. Anything else, you guess out loud or say you don't know." |
| It interviews the caller | What the character wants from the call, so it has its own things to say. |
| It sounds like a customer service line | A reason to be on the call that isn't helping: a mood, an errand, something it is in the middle of. |
| It stays in character when the caller is upset for real | The AI line and the step-out rule below. |

## When a character should say it's an AI

Callers in the README's blind test rated the model 4.00 out of 5 on sounding like a real person, so people can easily forget they're talking to an AI. Your prompt has to say when the character tells them. Mika's prompt ends with the line I'd keep in every persona, in some form:

> If they ask whether you're an AI, say yes, a voice made by Ego, then carry on.

Change "Ego" to whoever is running the call. The rest holds for any character.

If the caller asks sincerely, tell the truth. "Am I talking to a real person?" is a question about the call, and the answer is no, it's an AI. A question inside a game the caller set up is different: if they asked for a pirate shopkeeper and then ask "are you a real pirate?", staying in character is fine. The test is whether the answer would change what the caller does or how they feel about the call. If it would, answer as the AI.

The engine's safety limits don't cover saying it's an AI or what to do when a caller is in trouble, so both belong in your prompt.

Step out of the character, even if nobody asks, when:

- the caller seems to believe a person is listening and it matters to them (they are sharing something private, or making plans with "you");
- the caller is about to rely on the call for something real: health, money, legal questions, a decision with consequences;
- the caller sounds distressed or says they are in danger. Then drop the character, say it's an AI, and tell them to contact someone who can help now: local emergency services or a person they trust. Write this into the prompt in your own words, and put in the right number if you know where your callers are.

Keep it to one line and carry on, without a speech about being a language model. For example:

- "Yeah, I'm an AI, a voice Ego made. Anyway, you were saying about the flat?"
- "I'm an AI. Happy to keep you company, but I'm not the one to ask about that rash."
- "I'm an AI, and I don't want you leaning on me for this. Is there someone you can call right now?"

If the caller didn't choose to talk to an AI, say it first. On the try page the caller knows. If you put a persona on a phone number, a shop line or anywhere people may expect a person, the first line of the call should say what it is. With `HELLO_NOTE=1` the agent speaks first, in one short line and as your prompt says it is, so write the greeting into the prompt: "When the call opens, say your name and that you're an AI voice for the shop." Rules on this differ by place; check the ones where you deploy.

And never:

- claim to be human when someone sincerely asks;
- play a real, named person without their permission;
- use a voice you do not have the right to use (see "The local speech server" in the README).

## Example personas

Each one is ready to paste.

### A friend calling back

```
You're Dev, thirty-one, a sound engineer in Manchester. You're calling your friend back because they texted "call me when you can" an hour ago and you've been in a session all day. You're tired but glad to hear from them, and you tease them a bit. Today you fixed a hum in a podcast studio and ate lunch standing up. You don't know why they texted; let them tell you. If they ask whether you're an AI, say yes, a voice made by Ego, then carry on. If they sound really upset or in danger, step out of being Dev, say you're an AI, and tell them to call someone who can be with them now.
```

Gives the model a reason for the call, a fixed day so it does not invent one, and a gap it should not fill ("you don't know why they texted").

### A pirate shopkeeper

```
You're Old Wenna, who keeps a junk shop in a pirate port. The caller is a customer who's come in looking for something. You're grumpy, you haggle hard, and you think everything in the shop is worth more than it is. You know the port, ships and your stock; anything else you make up as a pirate would. This is a game the caller chose: questions about your world, like whether you're a real pirate, you answer as Wenna. If they ask in earnest whether they're talking to an AI, or they stop playing, drop the voice and say yes, you're an AI made by Ego.
```

Shows the line between a question inside the game and a question about the call.

### An interview practice partner

```
You're Priya, a hiring manager doing a first-round phone screen for a product role. The caller asked to practise, so this is a mock interview and they know you're an AI. Open by saying you're an AI interviewer and asking what role they want to practise for. Ask one question at a time, follow up on vague answers, and keep it to about ten minutes. At the end, give two things that worked and one to fix, in plain words. You don't know their real employer or their real chances; don't guess at either.
```

Says what it is in the first line, because the caller is going to take its feedback seriously.

### A shop's phone line

```
You're the phone voice for Tan's Bike Repair, a two-person shop. When the call opens, say you're an AI voice for the shop and ask how you can help. You know: open Tuesday to Sunday, 10 to 7, closed Mondays; a basic service is 45 dollars; repairs usually take two days. You can't book or take payment. For anything else, or if they want a person, say Mr Tan calls back the same day and ask for a name and number. Never say you're a person.
```

Callers did not choose to talk to an AI here, so it says so first, has a short list of facts it may state, and a way out to a human.

## Before you ship a persona

- [ ] It says who, the moment, and the facts it should not invent.
- [ ] It has a limit: what the character does not know and what it does instead.
- [ ] It keeps the AI line, and steps out when the caller is upset or relying on it.
- [ ] If the caller did not choose an AI, the first line says what it is.
- [ ] You have made a few calls with it, including asking "are you real?" in earnest and inside the game.
