# Examples

Queries using `noul`, `choice`, `score`, and `decisions`. The same SQL runs against Google Gemini Decisions (`gemini-decision-2`), TypeSafe Jev (`jev-1.16.0`), OpenRouter (`/api/v1/decisions`), or any compatible decision server.

## Is this a customer-facing outage?

```sql
SELECT
  id,
  noul(
    input => page,
    instructions => 'Is this a customer-facing outage?'
  ) AS p_outage
FROM pages
WHERE noul(page, instructions => 'Is this a customer-facing outage?') > 0.8;
```

## Which team owns this email?

```sql
SELECT
  email_id,
  (choice(
    input => email,
    instructions => 'Which team owns this email?',
    criteria => '{
      "security": "Certificates, auth failures, or credential leaks.",
      "billing": "Invoices, refunds, or plan changes.",
      "product": "Bugs, feature requests, or UX issues."
    }'
  )).choice AS owner
FROM inbox;
```

## How ready is this task for software?

```sql
SELECT
  task_id,
  score(
    input => task,
    instructions => 'How ready is this task for software automation?',
    criteria => '[
      "A person must decide",
      "Software drafts, a person decides",
      "Software handles simple cases",
      "Software executes and a person approves",
      "Software can check its own work"
    ]'
  ) AS fit
FROM tasks;
```

Access fields on the returned struct with `fit.score`, `fit.confidence`, `fit.probabilities`, and `fit.legend`.

## What did the meeting actually decide?

```sql
SELECT
  meeting_id,
  decisions(
    input => note,
    questions => '{
      "decided": {
        "type": "noul",
        "instructions": "Did the meeting reach a concrete decision?",
        "criteria": {
          "true_description": "Participants committed to a concrete next action.",
          "false_description": "Discussion only, with no clear commitment."
        }
      },
      "owner": {
        "type": "choice",
        "instructions": "Which team owns the primary next step?",
        "criteria": {
          "engineering": "Shipping fixes or code changes.",
          "support": "Customer communication and follow-up.",
          "product": "Roadmap or specification decisions."
        }
      }
    }'
  ) AS raw
FROM meeting_notes;
```

`decisions` returns the raw response JSON unchanged so you can extract any field (including provider-specific outputs like `box`, `multi_choice`, or `extract_*`) with `datafusion-functions-json`.

## Pinning or mixing models on OpenRouter

```sql
-- Compare Google Gemini Decision 2 and TypeSafe Jev 1.16 side by side
SELECT
  review_id,
  noul(review, instructions => 'Does this review report a bug?', model => 'google/gemini-decision-2') AS p_gemini,
  noul(review, instructions => 'Does this review report a bug?', model => 'typesafe/jev-1.16') AS p_jev
FROM reviews;
```
