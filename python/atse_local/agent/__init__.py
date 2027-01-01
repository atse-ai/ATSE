"""`atse agent`: a model that works in one folder with tools, alone or with helpers that read and search at the same time.

tools.py    list, read, search, change files; run a command. Only inside the folder; every change can be undone
loop.py     model -> tools -> model until done; keeps the history inside the model's context
helpers.py  the tool that hands parts of a job to helpers, each with a context of its own
client.py   the model behind an OpenAI-compatible address (ATSE's own server)
cli.py      the terminal command
"""
