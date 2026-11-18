Paper 2: optional ChatGPT rater (300 tasks). These instructions are for you, not for ChatGPT.
OPTIONAL and non-blocking: Paper 2 does not wait for this.

Files
  00_rubric_message.txt  The FIRST message you paste into ChatGPT. It is not instructions for you:
                         it is the Eloundou rubric plus the answer format ChatGPT must use.
  batch_1.txt to batch_6.txt  Messages 2 to 7. Each has 50 tasks (ID | occupation | task).
                              No human labels.
  subset_ids.csv, SHA256SUMS  For the record. Don't paste these.

Steps (about 30 to 45 min)
  1. Start ONE new chat with the frontier model (e.g. GPT-6 Astra). If you can, turn off memory and
     custom instructions for this chat, and web search or browsing.
  2. Paste the whole of 00_rubric_message.txt. ChatGPT should answer "READY".
  3. Paste batch_1.txt. ChatGPT should answer with CSV only: the header id,label then 50 lines,
     e.g. v00007,E1
  4. Repeat for batch_2.txt to batch_6.txt, in order, in the SAME chat.
  5. Save the six replies as files (e.g. reply_1.csv to reply_6.csv), or paste them back to Claude.
     If a reply has extra text or misses lines, send it as it is. Don't fix or re-ask.
     (If ChatGPT stops halfway through a batch, it's fine to type "continue" once; tell Claude
     you did.)
  6. Write down the exact model name shown in the app, the date and time, and your plan
     (Plus or Pro).
  7. Put the replies and that note in this folder, or send them to Claude.
