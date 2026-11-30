"""Thirty questions the controller was never tuned on, for the "any question" check.

`[OURS]` A review panel types its own questions, not GSM8K items. These cover what a
panel is likely to try - facts, explanations, creative writing, jokes, advice, code,
arithmetic, a translation and non-English text - and none comes from a benchmark the
policy search saw. Fixed before any result was looked at; do not edit to improve a score.
"""
QUESTIONS = [
    # facts and explanations
    ("fact", "Who was the first person to walk on the moon?"),
    ("fact", "What is the capital of Australia, and why is it not Sydney?"),
    ("explain", "Explain how a vaccine trains the immune system, in simple words."),
    ("explain", "Why do we have seasons on Earth?"),
    ("explain", "What is the difference between machine learning and deep learning?"),
    ("explain", "How does a refrigerator keep food cold?"),
    ("explain", "Explain blockchain to a ten year old."),
    # creative
    ("creative", "Write a short poem about the monsoon rain."),
    ("creative", "Write a two-paragraph story about a robot who learns to cook."),
    ("creative", "Tell me a joke about computers."),
    ("creative", "Write a motivational message for students before their exams."),
    ("essay", "Write a short essay on the importance of clean energy."),
    ("essay", "What are the advantages and disadvantages of social media?"),
    # advice and lists
    ("advice", "Give me five tips to improve my sleep."),
    ("advice", "How should I prepare for a job interview?"),
    ("list", "List the planets of the solar system in order from the sun."),
    ("list", "Name ten common fruits and their colours."),
    # code
    ("code", "Write a Python function that reverses a string."),
    ("code", "Write a SQL query to find the second highest salary from an Employee table."),
    ("code", "Explain what a for loop does in Python with an example."),
    ("code", "Write a JavaScript function to check whether a word is a palindrome."),
    ("code", "What is the time complexity of binary search and why?"),
    # arithmetic and reasoning
    ("math", "If a train travels 300 km in 4 hours, what is its average speed?"),
    ("math", "A shop gives a 20% discount on a 2500 rupee shirt. What is the final price?"),
    ("math", "What is 17 multiplied by 23? Show your steps."),
    ("reason", "If all cats are animals and some animals are black, are all cats black?"),
    # translation and other languages
    ("translate", "Translate 'Good morning, how are you?' into Hindi and French."),
    ("telugu", "తెలంగాణ రాజధాని ఏది? దాని గురించి కొంచెం చెప్పండి."),
    ("hindi", "भारत का राष्ट्रीय पशु कौन सा है?"),
    ("chat", "Hi! What can you help me with today?"),
]
