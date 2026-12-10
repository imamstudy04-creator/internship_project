import random
import re

CRISIS = re.compile(r"\b(kill myself|suicid|self.?harm|hurt myself|end my life|not safe|want to die)\b", re.I)
RESPONSES = {
 "stress": ["That sounds like a lot to carry. Would a two-minute breathing break or breaking the next task into a small step feel manageable?", "When pressure builds, pausing can help. Try the breathing activity, then choose one small next step."],
 "exam": ["Exam pressure can feel intense. Try a short breathing pause, then work in one small study block with a clear stopping point."],
 "anxiety": ["That sounds uncomfortable. You could try grounding by noticing what is around you, or talk with someone you trust."],
 "sadness": ["I’m sorry this feels heavy. A small comforting activity or reaching out to a trusted person may help you feel less alone with it."],
 "sleep": ["A steady wind-down time and putting screens aside before bed may support a calmer routine. You can explore a small sleep habit in Habits."],
 "loneliness": ["Feeling disconnected can be hard. Is there one trusted person you could message or spend a little time with today?"],
 "motivation": ["Try making the first step so small it takes two minutes. Starting gently is enough for now."],
 "focus": ["A short screen break, water, and one clearly defined task can make it easier to restart. You might try a 15-minute focus block."],
 "confidence": ["You don’t need to solve everything at once. Think of one thing you handled recently, even if it was small."],
 "positive": ["I’m glad there’s something feeling good today. What helped make that moment possible?"],
 "healthy": ["A balanced routine can include sleep, movement, breaks, and connection. Pick one small habit that feels realistic."],
 "greeting": ["Hi! I can help you explore stress, sleep, focus, and simple wellness habits. What’s on your mind?"],
 "help": ["I can offer general wellness ideas, breathing and grounding activities, and links to habits. I’m not a clinician or a substitute for professional help."],
 "general": ["Thanks for sharing that. What feels like the most helpful small next step right now?"]}
INTENTS={"exam":["exam","test","school pressure","studying"],"stress":["stress","overwhelmed","pressure"],"anxiety":["anxious","anxiety","nervous","worry"],"sadness":["sad","down","upset","cry"],"sleep":["sleep","insomnia","tired","bedtime"],"loneliness":["lonely","alone","isolated"],"motivation":["motivat","procrastinat","can't start"],"focus":["focus","concentrat","distract"],"confidence":["confidence","worthless","not good enough"],"positive":["happy","good mood","excited","great"],"healthy":["healthy","exercise","water","routine"],"greeting":["hello","hi","hey"],"help":["help","what can you do"]}
def reply(message):
    if CRISIS.search(message):
        return {"intent":"urgent_support","reply":"I’m really sorry you’re dealing with this. Please tell a trusted adult now and stay with someone who can support you. If you may be in immediate danger in India, call 112. You can also contact a qualified mental health professional or local crisis service.","link":None}
    low=message.lower(); intent=next((k for k,words in INTENTS.items() if any(w in low for w in words)),"general")
    link="/stress-relief" if intent in ("stress","exam","anxiety") else "/habits" if intent=="sleep" else None
    return {"intent":intent,"reply":random.choice(RESPONSES[intent]),"link":link}
