# PostgreSQL schema for diarized meeting data

Цель схемы - хранить результат пайплайна `audio/video -> Whisper -> diarization -> NER -> summaries -> contradictions` так, чтобы данные были удобны для web-app, BI-аналитики и последующей проверки качества моделей.

Ключевая идея: не пытаться хранить весь результат только как JSON. JSON-файл пайплайна остается артефактом и audit trail, но рабочая модель в PostgreSQL должна быть нормализованной: встречи, локальные спикеры, сегменты, агрегированные реплики, сущности, summary и найденные расхождения.

## Основные решения

1. **PostgreSQL + pgvector** - основной выбор. Реляционная модель хорошо покрывает связи `project -> meeting -> segment -> entity/summary`, а `pgvector` нужен для поиска близких/противоречивых summary по cosine distance.
2. **Локальный speaker label не равен человеку**. `Speaker_1` в одной встрече и `Speaker_1` в другой встрече - это разные локальные кластеры. Поэтому нужен отдельный слой `meeting_speakers`, а глобальный `speakers` заполняется только после ручного или полуавтоматического сопоставления.
3. **Сегменты Whisper - атомарный факт**. Таблица `transcript_segments` хранит исходные diarized-сегменты с `start/end/text/speaker/prob`. Это главный источник для воспроизведения telemost-текста, ссылок на аудио и последующей аналитики.
4. **Speaker turns - производный слой для интерфейса**. В web-app пользователю чаще нужны не микросегменты Whisper, а непрерывные реплики одного спикера. Поэтому `speaker_turns` хранит склеенные соседние сегменты одного `meeting_speaker`.
5. **Processed text отделен от raw text**. NER, summary и определения сущностей не должны затирать исходную расшифровку. Они живут в отдельных таблицах и ссылаются на raw-сегменты/turns.
6. **Артефакты MLflow и диагностика диаризации сохраняются**. `diarization_runs` фиксирует `run_id`, режим, параметры VAD-grid, метрики кластеризации и ссылку на модель.
7. **NER/review lifecycle хранится отдельно от самих mentions**. `entity_mentions` фиксирует факты упоминаний и их adjudication, а `meeting_analysis_states` отвечает за состояние обработки встречи в UI: `pending`, `running`, `review`, `done`, `error`.
8. **История правок mention append-only**. Inline-редактирование, approve/reject, bulk review и автоматическая разметка создают события в `entity_mention_events`. Это позволяет показать audit trail в web-app и не терять данные при `Delete`, который в обычном workflow означает `rejected`, а не физическое удаление.
9. **Иерархия идентификации: Голос -> Участник проекта -> Пользователь**.
   - `speakers` — глобальный голосовой профиль. Он может быть связан с `users`, но не обязан: внешний участник может не иметь аккаунта.
   - `project_memberships` — участие человека в конкретном проекте. Оно может ссылаться на `users`, на `speakers` или на оба объекта.
   - `meeting_speakers` — локальный кластер внутри встречи. Если заполнен `project_membership_id`, именно он является каноническим источником проектной роли и пользователя для этой встречи.
   Такая структура оставляет быстрый путь биометрического распознавания через `speaker_id`, но не допускает неоднозначности: связь через `project_membership_id` имеет приоритет и должна быть согласована со `speaker_id`.
10. **Внутренний/внешний контур хранится явно**. Для аналитики и фильтрации нужен признак `is_internal` на уровне `users`, `project_memberships` и `speakers`: пользователь может быть внешним клиентом, внутренним сотрудником или вообще отсутствовать в системе, если это только голос из записи. При этом `is_internal` в производных слоях лучше считать денормализованным снимком на момент участия, а не независимой истиной.
11. **Интеграция с внешними трекерами для анализа трудозатрат**. Схема позволяет связывать аналитические блоки (требования из `entity_summaries` или задачи из `meeting_summaries`) с реальными тикетами в Jira/Bitrix24 через `task_links`. Это дает возможность сопоставить обсужденные условия с фактическим выполнением и затраченным временем (`labor_hours`).
12. **Summaries и contradictions строятся после review или явного запуска**. `entity_summaries` и `contradiction_candidates` являются производными от `entity_mentions`, поэтому по умолчанию формируются после ручной проверки NER. Если пользователь запускает аналитику до review, UI должен явно показать, что результат построен по неподтвержденным mentions. После исправления/approve/reject/merge mentions ранее построенная аналитика считается устаревшей и требует regeneration.

## Целевая схема

```mermaid
erDiagram
    users ||--o{ user_role_assignments : has_roles
    users ||--o{ user_social_accounts : has_contacts
    app_roles ||--o{ user_role_assignments : assigned_as
    projects ||--o{ user_role_assignments : scopes_roles
    users ||--o{ project_memberships : participates
    projects ||--o{ meetings : contains
    projects ||--o{ project_memberships : has_team
    project_member_roles ||--o{ project_memberships : defines_role
    project_memberships ||--o{ meetings : organizes_optional
    speakers ||--o{ project_memberships : acts_as_member
    users ||--o{ speakers : can_be_identified_as
    meetings ||--o{ diarization_runs : processed_by
    meetings ||--o{ meeting_speakers : has_local_speakers
    speakers ||--o{ meeting_speakers : identifies_optional
    project_memberships ||--o{ meeting_speakers : identifies_project_participant
    meetings ||--o{ transcript_segments : has_raw_segments
    meeting_speakers ||--o{ transcript_segments : speaks
    meetings ||--o{ speaker_turns : has_turns
    meeting_speakers ||--o{ speaker_turns : speaks
    speaker_turns ||--o{ speaker_turn_segments : consists_of
    transcript_segments ||--o{ speaker_turn_segments : included_in
    meeting_speakers ||--o{ speaker_audio_samples : has_examples
    meetings ||--o{ meeting_summaries : summarized_as
    meetings ||--|| meeting_analysis_states : analyzed_as
    entity_dictionary ||--o{ entity_mentions : mentioned_as
    meetings ||--o{ entity_mentions : contains
    meeting_speakers ||--o{ entity_mentions : mentions
    speaker_turns ||--o{ entity_mentions : grounded_in
    users ||--o{ entity_mention_events : acts_on
    entity_mentions ||--o{ entity_mention_events : has_history
    entity_dictionary ||--o{ entity_summaries : summarized_for
    meeting_speakers ||--o{ entity_summaries : has_position
    meetings ||--o{ entity_summaries : scoped_to
    entity_summaries ||--o{ contradiction_candidates : left_summary
    entity_summaries ||--o{ contradiction_candidates : right_summary

    projects ||--o{ external_task_trackers : uses_trackers
    external_task_trackers ||--o{ external_tasks : contains_tasks
    external_tasks ||--o{ task_links : linked_to
    meeting_summaries ||--o{ task_links : relates_to
    entity_summaries ||--o{ task_links : relates_to
    entity_mentions ||--o{ task_links : relates_to

    users {
        uuid id PK
        text email
        text full_name
        boolean is_active
        boolean is_staff
        boolean is_superuser
        boolean is_internal
        text department
        jsonb external_refs
        timestamptz created_at
    }

    user_social_accounts {
        uuid id PK
        uuid user_id FK
        text provider
        text external_id
        text username
        boolean is_verified
        boolean is_notifications_enabled
        jsonb metadata
        timestamptz created_at
    }

    app_roles {
        uuid id PK
        text code
        text name
        text description
    }

    project_member_roles {
        uuid id PK
        text code
        text name
        text description
    }

    user_role_assignments {
        uuid user_id FK
        uuid role_id FK
        uuid project_id FK
        timestamptz assigned_at
    }

    projects {
        uuid id PK
        text name
        text description
        text status
        timestamptz created_at
    }

    project_memberships {
        uuid id PK
        uuid project_id FK
        uuid user_id FK
        uuid speaker_id FK
        uuid role_id FK
        boolean is_project_manager
        boolean is_internal
        text display_name
        timestamptz joined_at
    }

    meetings {
        uuid id PK
        uuid project_id FK
        uuid organizer_membership_id FK
        text title
        date meeting_date
        text source_file_path
        text audio_file_path
        numeric duration_s
        text language
        jsonb pipeline_metadata
        timestamptz created_at
    }

    speakers {
        uuid id PK
        uuid user_id FK
        text display_name
        text role
        text department
        text speaker_type
        boolean is_internal
        jsonb external_refs
    }

    meeting_speakers {
        uuid id PK
        uuid meeting_id FK
        uuid speaker_id FK
        uuid project_membership_id FK
        text local_label
        numeric confidence
        boolean is_identified
        jsonb cluster_metadata
    }

    diarization_runs {
        uuid id PK
        uuid meeting_id FK
        text mlflow_run_id
        text mode
        integer speaker_count
        integer train_windows_count
        jsonb params
        jsonb metrics
        jsonb training_metadata
    }

    transcript_segments {
        uuid id PK
        uuid meeting_id FK
        uuid meeting_speaker_id FK
        text source_segment_id
        numeric start_s
        numeric end_s
        text text
        numeric prob
        text speaker_second
        numeric prob_second
        boolean was_hdbscan_noise
    }

    speaker_turns {
        uuid id PK
        uuid meeting_id FK
        uuid meeting_speaker_id FK
        text source_turn_id
        numeric start_s
        numeric end_s
        text text
        numeric confidence
    }

    speaker_turn_segments {
        uuid speaker_turn_id FK
        uuid transcript_segment_id FK
        integer position
    }

    speaker_audio_samples {
        uuid id PK
        uuid meeting_speaker_id FK
        numeric start_s
        numeric end_s
        text audio_path
        numeric distance_to_centroid
        boolean is_centroid_example
    }

    meeting_summaries {
        uuid id PK
        uuid meeting_id FK
        text summary_text
        text model_name
        jsonb prompt_metadata
    }

    meeting_analysis_states {
        uuid id PK
        uuid meeting_id FK
        text ner_status
        text pipeline_version
        text model_id
        numeric review_threshold
        timestamptz started_at
        timestamptz completed_at
        timestamptz last_processed_at
        text error_code
        text error_message
        jsonb metrics
        jsonb metadata
        timestamptz updated_at
    }

    entity_dictionary {
        uuid id PK
        uuid project_id FK
        text canonical_name
        text category
        text description
        jsonb aliases
        numeric confidence
        text canonicalization_method
        text source
        text taxonomy_version
    }

    entity_mentions {
        uuid id PK
        uuid meeting_id FK
        uuid meeting_speaker_id FK
        uuid speaker_turn_id FK
        uuid entity_id FK
        numeric start_s
        numeric end_s
        text mention_text
        text normalized_text
        text category
        text pipeline_version
        text model_id
        numeric confidence
        text annotation_source
        text adjudication_status
        boolean needs_human_review
        boolean coref_resolved
        boolean is_gold
        text canonical_name_hint
        text context_evidence
        jsonb raw_payload
        uuid created_by_user_id FK
        timestamptz created_at
        timestamptz updated_at
    }

    entity_mention_events {
        uuid id PK
        uuid mention_id FK
        uuid actor_user_id FK
        text event_type
        text source
        jsonb field_changes
        jsonb metadata
        timestamptz created_at
    }

    entity_summaries {
        uuid id PK
        uuid meeting_id FK
        uuid meeting_speaker_id FK
        uuid entity_id FK
        text summary_text
        text relation_type
        vector embedding
        jsonb source_refs
    }

    contradiction_candidates {
        uuid id PK
        uuid entity_id FK
        uuid left_summary_id FK
        uuid right_summary_id FK
        numeric cosine_distance
        text status
        text llm_verdict
        text analyst_comment
    }

    external_task_trackers {
        uuid id PK
        uuid project_id FK
        text type
        text name
        text base_url
        jsonb api_config
        timestamptz created_at
    }

    external_tasks {
        uuid id PK
        uuid tracker_id FK
        text external_id
        text title
        text description
        text status
        numeric labor_hours
        text external_url
        jsonb metadata
        timestamptz created_at
    }

    task_links {
        uuid id PK
        uuid external_task_id FK
        uuid linked_entity_id
        text linked_entity_type
        text link_type
        numeric confidence
        text comment
        timestamptz created_at
    }
```

## Таблицы ядра

### `users`

Пользователи web-приложения. В Django это, скорее всего, будет кастомная user model на базе `AbstractUser` или `AbstractBaseUser`; в документе таблица описана логически, не как буквальная замена всем стандартным auth-таблицам Django.

Минимальные поля:

- `id uuid primary key`
- `email text not null unique`
- `full_name text`
- `is_active boolean not null default true`
- `is_staff boolean not null default false`
- `is_superuser boolean not null default false`
- `is_internal boolean not null default true` - внутренний сотрудник или внешний пользователь/клиент
- `department text`
- `position text`
- `external_refs jsonb` - AD/LDAP/email/табельный номер/идентификаторы внешних систем
- `created_at timestamptz not null`

### `user_social_accounts`

Таблица для интеграции с мессенджерами и внешними системами идентификации.

Минимальные поля:

- `id uuid primary key`
- `user_id uuid references users(id)`
- `provider text not null` - например, `telegram`, `slack`
- `external_id text not null` - ID пользователя во внешней системе (например, chat_id)
- `username text` - никнейм пользователя
- `is_verified boolean not null default false`
- `is_notifications_enabled boolean not null default true`
- `metadata jsonb`
- `created_at timestamptz not null`

Рекомендуемый constraint:

- `unique (provider, external_id)` - чтобы один аккаунт мессенджера не привязали к двум пользователям.

### `app_roles`

Роли приложения (глобальные или проектные права доступа). Их можно реализовать через стандартные Django `Group`/`Permission`, но на уровне доменной схемы полезно явно зафиксировать набор ролей.

Минимальные поля:

- `id uuid primary key`
- `code text not null unique` - например `admin`, `project_manager`, `analyst`, `viewer`
- `name text not null`
- `description text`

### `project_member_roles`

Справочник проектных ролей (функциональные роли в команде). Отвечает на вопрос "кем является человек на проекте" с точки зрения бизнес-логики, а не прав доступа.

Минимальные поля:

- `id uuid primary key`
- `code text not null unique` - например `manager`, `analyst`, `developer`, `architect`, `customer_stakeholder`
- `name text not null`
- `description text`

Если в проекте достаточно знать только функциональную роль, то менеджера можно определять по `project_memberships.role_id`. Если же нужен ровно один ответственный PM для карточки проекта, оставляем дополнительный флаг `project_memberships.is_project_manager` и защищаем его частичным unique index.

### `user_role_assignments`

Назначение ролей пользователям. Поле `project_id` nullable: если оно пустое, роль глобальная; если заполнено, роль действует только в рамках проекта.

Минимальные поля:

- `user_id uuid references users(id)`
- `role_id uuid references app_roles(id)`
- `project_id uuid references projects(id) null`
- `assigned_at timestamptz not null`
- `assigned_by_user_id uuid references users(id) null`

Рекомендуемый constraint:

- для глобальных ролей: `unique (user_id, role_id) where project_id is null`
- для проектных ролей: `unique (user_id, role_id, project_id) where project_id is not null`

Важно: простой `unique (user_id, role_id, project_id)` в PostgreSQL не защитит от дублей глобальных ролей, потому что `NULL` в `project_id` не считается равным другому `NULL`. Альтернатива для PostgreSQL 15+ - `unique nulls not distinct (user_id, role_id, project_id)`.

### `projects`

Проект или клиентский контур, внутри которого группируются встречи.

Минимальные поля:

- `id uuid primary key`
- `name text not null`
- `description text`
- `status text` - например `active`, `paused`, `closed`
- `created_at timestamptz not null`

У проекта должен быть менеджер. Практически это лучше хранить на уровне `project_memberships`: так менеджер одновременно является участником проекта, имеет функциональную роль и наследует признаки внутренний/внешний. Отдельный `projects.manager_membership_id` не нужен на первом этапе, потому что он дублирует `project_memberships.is_project_manager` и создает циклическую ссылку `projects -> project_memberships -> projects`.

### `project_memberships`

Состав команды проекта. Эта таблица связывает человека (через `user_id`, `speaker_id` или оба поля) с конкретным проектом и ролью.

Минимальные поля:

- `id uuid primary key`
- `project_id uuid references projects(id)`
- `user_id uuid references users(id) null` - ссылка на аккаунт (если есть)
- `speaker_id uuid references speakers(id) null` - ссылка на глобальный голосовой профиль
- `role_id uuid references project_member_roles(id)`
- `is_project_manager boolean not null default false`
- `is_internal boolean not null`
- `display_name text` - имя участника в контексте проекта, полезно для внешних участников без аккаунта
- `organization text`
- `joined_at timestamptz`
- `left_at timestamptz`

`role_id` отвечает за функциональную роль участника (`developer`, `analyst`, `customer_stakeholder`). `is_project_manager` лучше трактовать уже не как еще одну роль, а как признак единственного ответственного менеджера проекта. Если такой отдельный accountable PM не нужен, поле можно убрать и выводить менеджеров по `role_id`.

Рекомендуемые constraints:

- `unique (project_id, user_id)` для участников с учетной записью
- `unique (project_id, speaker_id)` для участников без учетной записи, но с голосовым профилем
- частичный unique index на менеджера проекта: `unique (project_id) where is_project_manager`
- `check (user_id is not null or speaker_id is not null or display_name is not null)` - чтобы membership не был полностью пустой карточкой

Инвариант идентичности:

- если заполнены `user_id` и `speaker_id`, а у `speakers.user_id` тоже есть значение, то `project_memberships.user_id` должен совпадать со `speakers.user_id`;
- этот инвариант нельзя выразить обычным `check`, потому что он смотрит в другую таблицу. Его стоит enforce-ить через Django validation, database trigger или сервис идентификации.

### `meetings`

Одна запись встречи и общий результат транскрибации.

Минимальные поля:

- `id uuid primary key`
- `project_id uuid references projects(id)`
- `organizer_membership_id uuid references project_memberships(id) null`
- `title text not null`
- `meeting_date date`
- `source_file_path text` - исходный mp4/webm/m4a
- `audio_file_path text` - извлеченная или нормализованная audio-дорожка
- `transcript_json_path text` - путь к исходному JSON-артефакту
- `telemost_txt_path text` - путь к человекочитаемому transcript
- `duration_s numeric`
- `language text`
- `asr_model text`
- `transcription_time_s numeric`
- `rtf numeric`
- `pipeline_metadata jsonb`
- `created_at timestamptz not null`

`pipeline_metadata` можно использовать для сохранения полей, которые пока не стали стабильной частью схемы.

### `diarization_runs`

Запуск диаризации для встречи. Нужен, чтобы понимать, какой MLflow run и какие параметры породили текущую разметку.

Минимальные поля:

- `id uuid primary key`
- `meeting_id uuid references meetings(id)`
- `mlflow_run_id text`
- `mode text check (mode in ('train', 'infer'))`
- `speaker_count integer`
- `segments_count integer`
- `windows_count integer`
- `train_windows_count integer`
- `skipped_segments_count integer`
- `skipped_segment_ids integer[]`
- `params jsonb`
- `metrics jsonb`
- `training_metadata jsonb`
- `created_at timestamptz not null`

Сюда напрямую ложатся текущие поля из JSON:

- `mode`
- `run_id`
- `windows_count`
- `train_windows_count`
- `segments_count`
- `speaker_count`
- `skipped_segments_count`
- `skipped_segment_ids`
- `training_metadata`
- `metrics`

### `speakers`

Глобальная карточка человека, который может быть распознан как говорящий. Это не то же самое, что `users`: часть спикеров может не иметь доступа к web-app, но все равно должна участвовать в аналитике.

Минимальные поля:

- `id uuid primary key`
- `user_id uuid references users(id) null`
- `display_name text`
- `role text`
- `department text`
- `speaker_type text` - например `employee`, `customer`, `contractor`, `unknown`
- `is_internal boolean not null default false`
- `external_refs jsonb` - AD/email/внутренние идентификаторы
- `created_at timestamptz not null`

Если diarization-кластер был сопоставлен с участником проекта, для аналитики используется канонический путь:

`meeting_speakers -> project_memberships -> users`.

Если `project_membership_id` не заполнен, используется запасной путь:

`meeting_speakers -> speakers -> users`.

Так мы избегаем ситуации, когда один и тот же локальный спикер одновременно указывает на двух разных пользователей. При сохранении `meeting_speakers` система должна проверять, что `meeting_speakers.speaker_id` не конфликтует с `project_memberships.speaker_id` и `project_memberships.user_id`.

### `meeting_speakers`

Локальный спикер внутри конкретной встречи. Связывает результат диаризации (`local_label`) с глобальной личностью и проектной ролью.

**Правило консистентности:** Если заполнены и `speaker_id`, и `project_membership_id`, они должны указывать на одного и того же человека. Система отдает приоритет `project_membership_id` для определения пользователя, роли и признака внутренний/внешний в рамках встречи. `speaker_id` в этом случае остается биометрическим подтверждением, а не отдельным источником пользователя.

Минимальные поля:

- `id uuid primary key`
- `meeting_id uuid references meetings(id)`
- `speaker_id uuid references speakers(id) null` - кого узнала система (биометрия)
- `project_membership_id uuid references project_memberships(id) null` - кто это в контексте проекта (назначение)
- `local_label text not null` - например `Speaker_1`
- `display_label text` - как показывать в UI до идентификации
- `confidence numeric`
- `is_identified boolean not null default false`
- `cluster_metadata jsonb`

`speaker_id` отвечает за глобальную голосовую идентичность говорящего, а `project_membership_id` - за его роль именно в этом проекте. В типовом случае после ручной идентификации заполняются оба поля: `speaker_id` берется из выбранного `project_memberships.speaker_id` или создается вместе с ним. Если говорящий неизвестен, обе ссылки остаются пустыми, но `local_label` сохраняется.

Рекомендуемый constraint:

- `unique (meeting_id, local_label)`

Инвариант идентичности:

- если `project_membership_id` заполнен и у соответствующего `project_memberships.speaker_id` есть значение, то оно должно совпадать с `meeting_speakers.speaker_id`;
- если у `project_memberships.speaker_id` значения еще нет, ручная идентификация может сначала заполнить `project_memberships.speaker_id`, а затем `meeting_speakers.speaker_id`;
- если `project_membership_id` ведет к `user_id = A`, а `speaker_id` ведет к `speakers.user_id = B`, где `A != B`, запись надо отклонять как конфликт идентификации.

### `transcript_segments`

Атомарные diarized-сегменты Whisper. Именно отсюда восстанавливается `*_telemost.txt` и таймлайны.

Минимальные поля:

- `id uuid primary key`
- `meeting_id uuid references meetings(id)`
- `meeting_speaker_id uuid references meeting_speakers(id) null`
- `source_segment_id text not null` - source key из ASR/diarization-контракта, например `14` или `seg_000014`
- `start_s numeric not null`
- `end_s numeric not null`
- `text text not null`
- `speaker_label text` - денормализованный label из JSON на случай отсутствия `meeting_speaker_id`
- `prob numeric`
- `speaker_second text`
- `prob_second numeric`
- `was_hdbscan_noise boolean not null default false`
- `raw_payload jsonb`

Рекомендуемые constraints:

- `unique (meeting_id, source_segment_id)`
- `check (end_s >= start_s)`

### `speaker_turns`

Склеенные подряд сегменты одного спикера. Это удобнее для UI, NER и summary, чем микросегменты Whisper.

Минимальные поля:

- `id uuid primary key`
- `meeting_id uuid references meetings(id)`
- `meeting_speaker_id uuid references meeting_speakers(id)`
- `source_turn_id text not null` - source key для round-trip и резолюции NER-предсказаний
- `start_s numeric not null`
- `end_s numeric not null`
- `text text not null`
- `segments_count integer not null`
- `confidence numeric`

Рекомендуемые constraints:

- `unique (meeting_id, source_turn_id)`
- `check (end_s >= start_s)`

### `speaker_turn_segments`

Связующая таблица, чтобы каждый `speaker_turn` можно было развернуть обратно к исходным Whisper-сегментам.

Минимальные поля:

- `speaker_turn_id uuid references speaker_turns(id)`
- `transcript_segment_id uuid references transcript_segments(id)`
- `position integer not null`

Primary key:

- `(speaker_turn_id, transcript_segment_id)`

### `speaker_audio_samples`

Примеры аудио для каждого локального спикера. Это нужно для ручной идентификации спикера в web-app: пользователь может прослушать несколько фрагментов, ближайших к центроиду кластера.

Минимальные поля:

- `id uuid primary key`
- `meeting_speaker_id uuid references meeting_speakers(id)`
- `start_s numeric not null`
- `end_s numeric not null`
- `audio_path text`
- `distance_to_centroid numeric`
- `is_centroid_example boolean not null default false`
- `rank integer`

## Производные аналитические таблицы

### `meeting_summaries`

Общее summary встречи: что обсуждали, какие решения приняли, какие вопросы остались открытыми.

Минимальные поля:

- `id uuid primary key`
- `meeting_id uuid references meetings(id)`
- `summary_text text not null`
- `model_name text`
- `prompt_metadata jsonb`
- `created_at timestamptz not null`

### `meeting_analysis_states`

Состояние NER/analysis lifecycle для встречи. Эта таблица нужна web-app, потому что список встреч показывает статусы `Pending`, `Running`, `Done`, `Review`, `Error`, которые нельзя надежно вывести только из существования `entity_mentions`.

Минимальные поля:

- `id uuid primary key`
- `meeting_id uuid references meetings(id) unique`
- `ner_status text not null` - `pending`, `running`, `done`, `review`, `error`
- `pipeline_version text`
- `model_id text`
- `review_threshold numeric not null default 0.70`
- `started_at timestamptz`
- `completed_at timestamptz`
- `last_processed_at timestamptz`
- `error_code text`
- `error_message text`
- `metrics jsonb`
- `metadata jsonb`
- `updated_at timestamptz not null`

Семантика:

- `pending` - встреча импортирована, но NER еще не запускался;
- `running` - идет импорт/пересчет NER;
- `review` - NER завершен, но есть `entity_mentions.needs_human_review = true`;
- `done` - NER завершен, pending review больше нет;
- `error` - импорт/обработка завершились ошибкой, детали лежат в `error_code`, `error_message`, `metadata`.

Рекомендуемый constraint:

- `check (ner_status in ('pending', 'running', 'done', 'review', 'error'))`

### `entity_dictionary`

Справочник доменных сущностей: метрики, бизнес-процессы, элементы систем, методы учета, таблицы BI-модели.

Минимальные поля:

- `id uuid primary key`
- `project_id uuid references projects(id) null`
- `canonical_name text not null`
- `category text not null`
- `description text`
- `aliases jsonb not null default '[]'`
- `confidence numeric`
- `canonicalization_method text` - например `manual`, `llm_canonicalized`, `gold_import`
- `source text` - например `manual`, `llm`, `bi_model`, `web_app`
- `taxonomy_version text not null default 'v0.1'`
- `created_at timestamptz not null`

Рекомендуемый constraint:

- `unique (project_id, canonical_name, category)`

### `entity_mentions`

Факт упоминания сущности в конкретной встрече, конкретным локальным спикером, с привязкой к месту в transcript. Таблица хранит текущую версию mention после adjudication. История изменений хранится отдельно в `entity_mention_events`.

Минимальные поля:

- `id uuid primary key`
- `meeting_id uuid references meetings(id)`
- `meeting_speaker_id uuid references meeting_speakers(id) null`
- `speaker_turn_id uuid references speaker_turns(id) null`
- `entity_id uuid references entity_dictionary(id) null`
- `start_s numeric`
- `end_s numeric`
- `mention_text text not null`
- `normalized_text text`
- `category text not null`
- `pipeline_version text` - версия writer/import pipeline, например `writer-v3.2`
- `model_id text` - модель, породившая draft, например `qwen3-8b`
- `confidence numeric`
- `annotation_source text not null default 'llm_draft'` - `llm_draft`, `human`, `gold`, `import`
- `adjudication_status text not null default 'draft'` - `draft`, `approved`, `changed`, `rejected`, `merged`
- `needs_human_review boolean not null default false`
- `coref_resolved boolean not null default false`
- `is_gold boolean not null default false`
- `canonical_name_hint text`
- `context_evidence text`
- `raw_payload jsonb`
- `created_by_user_id uuid references users(id) null`
- `created_at timestamptz not null`
- `updated_at timestamptz not null`

Review semantics:

- `draft` - mention создан моделью или импортом и еще не подтвержден человеком;
- `approved` - mention подтвержден без содержательных изменений;
- `changed` - человек изменил surface text, normalized text, category или linked entity;
- `rejected` - mention отклонен и не должен попадать в approved export;
- `merged` - mention объединен с другой canonical entity или исправлен через dictionary.

`Delete` в UI трактуется как `adjudication_status='rejected'`, а не физическое удаление. Физическое удаление допустимо только как админская операция до production data.

Рекомендуемые constraints:

- `check (adjudication_status in ('draft', 'approved', 'changed', 'rejected', 'merged'))`
- `check (end_s is null or start_s is null or end_s >= start_s)`

### `entity_mention_events`

Append-only журнал событий по `entity_mentions`. Нужен для history panel в inline editor и для воспроизводимости human review: кто изменил mention, что изменил, из какого источника пришло событие.

Минимальные поля:

- `id uuid primary key`
- `mention_id uuid references entity_mentions(id)`
- `actor_user_id uuid references users(id) null` - пусто для автоматических событий модели/import pipeline
- `event_type text not null` - `created_by_model`, `created_by_gold`, `approved`, `changed`, `rejected`, `merged`, `bulk_reviewed`
- `source text not null` - `pipeline`, `human`, `admin`, `import`
- `field_changes jsonb not null default '{}'` - diff вида `{field: {old: ..., new: ...}}`
- `metadata jsonb not null default '{}'`
- `created_at timestamptz not null`

Рекомендуемые constraints:

- `check (event_type in ('created_by_model', 'created_by_gold', 'approved', 'changed', 'rejected', 'merged', 'bulk_reviewed'))`
- `check (source in ('pipeline', 'human', 'admin', 'import'))`

### `entity_summaries`

Позиция конкретного спикера по конкретной сущности в рамках встречи. Это главный слой для сравнения мнений и поиска противоречий.

Минимальные поля:

- `id uuid primary key`
- `meeting_id uuid references meetings(id)`
- `meeting_speaker_id uuid references meeting_speakers(id)`
- `entity_id uuid references entity_dictionary(id)`
- `summary_text text not null`
- `relation_type text` - например `requirement`, `current_state`, `proposal`, `problem`, `decision`
- `embedding vector(N)` - размерность зависит от выбранной embedding-модели
- `embedding_model text`
- `source_refs jsonb` - ссылки на `speaker_turns`, `transcript_segments` или интервалы
- `created_at timestamptz not null`

Рекомендуемый constraint:

- `unique (meeting_id, meeting_speaker_id, entity_id, relation_type)`

### `contradiction_candidates`

Пары summary по одной сущности, которые система считает потенциально противоречивыми или расходящимися.

Минимальные поля:

- `id uuid primary key`
- `entity_id uuid references entity_dictionary(id)`
- `left_summary_id uuid references entity_summaries(id)`
- `right_summary_id uuid references entity_summaries(id)`
- `cosine_distance numeric not null`
- `status text` - например `new`, `reviewing`, `confirmed`, `rejected`, `resolved`
- `llm_verdict text`
- `llm_explanation text`
- `analyst_comment text`
- `created_at timestamptz not null`
- `updated_at timestamptz not null`

## Интеграция с внешними системами трекинга

Этот слой позволяет связать результаты анализа встреч (требования, условия, задачи) с реальными задачами в Jira, Bitrix24 и других системах. Это необходимо для отслеживания цепочки: `Вводные условия на встрече -> Зафиксированные требования -> Реальные задачи -> Трудозатраты`.

### `external_task_trackers`

Настройки подключения к внешним системам трекинга задач.

Минимальные поля:

- `id uuid primary key`
- `project_id uuid references projects(id)` - к какому проекту относится трекер
- `type text not null` - например, `jira`, `bitrix24`, `youtrack`
- `name text` - понятное имя, например "Jira отдела разработки"
- `base_url text` - адрес инстанса
- `api_config jsonb` - параметры эндпоинтов и ссылки на секреты
- `created_at timestamptz not null`

В `api_config` не стоит хранить сырые access tokens/passwords. Лучше хранить `secret_ref` на переменную окружения, vault или Django secret backend.

### `external_tasks`

Задачи, импортированные из внешних систем.

Минимальные поля:

- `id uuid primary key`
- `tracker_id uuid references external_task_trackers(id)`
- `external_id text not null` - ID задачи в системе (например, `PROJ-123`)
- `title text not null`
- `description text`
- `status text` - текущий статус задачи
- `labor_hours numeric` - фактические трудозатраты (time spent)
- `external_url text` - прямая ссылка на задачу
- `metadata jsonb` - дополнительные поля (assignee, priority, tags)
- `created_at timestamptz not null`

Рекомендуемый constraint:

- `unique (tracker_id, external_id)`

### `task_links`

Связующая таблица между внутренними аналитическими объектами и внешними задачами.

Минимальные поля:

- `id uuid primary key`
- `external_task_id uuid references external_tasks(id)`
- `linked_entity_id uuid not null` - ID объекта (`entity_summaries`, `meeting_summaries`, `entity_mentions`)
- `linked_entity_type text not null` - тип связанного объекта (для реализации полиморфной связи)
- `link_type text` - характер связи: `requirement` (задача реализует требование), `condition` (задача вызвана условием), `implementation` (задача является реализацией обсуждения)
- `confidence numeric` - уверенность в автоматической привязке (если делал LLM)
- `comment text` - комментарий аналитика
- `created_at timestamptz not null`

Это полиморфная связь, поэтому обычный foreign key на `linked_entity_id` невозможен. Для строгой целостности можно позже заменить ее на три nullable FK (`meeting_summary_id`, `entity_summary_id`, `entity_mention_id`) с `check`, что заполнен ровно один. На этапе прототипа `linked_entity_type + linked_entity_id` рациональнее: меньше миграций при добавлении новых типов аналитических объектов.

## Как это ложится на текущий JSON

Текущий `data/output/*.json` импортируется так:

1. Корневые поля `audio_file`, `model`, `duration_s`, `transcription_time_s`, `rtf`, `text` попадают в `meetings`.
2. Блок `diarization` попадает в `diarization_runs`.
3. Уникальные значения `segments[*].speaker` создают записи в `meeting_speakers`.
4. Каждый `segments[*]` создает запись в `transcript_segments`.
5. Последовательные сегменты с одинаковым `meeting_speaker_id` склеиваются в `speaker_turns`; `source_turn_id` сохраняется как стабильный ключ для NER и экспорта.
6. Для каждого `meeting_speaker` можно выбрать несколько `speaker_audio_samples`: например, ближайшие к центроиду сегменты или самые уверенные фрагменты.
7. После ручной проверки пользователь связывает `meeting_speakers` с `speakers` и, если говорящий является участником проекта, с `project_memberships`.

NER/import workflow:

1. Перед запуском NER создается или обновляется `meeting_analysis_states` со статусом `running`.
2. `import_ner_predictions` резолвит `turn_id` из JSONL через `speaker_turns.source_turn_id`.
3. Для каждого предсказания создается `entity_dictionary` при необходимости и `entity_mentions` с `pipeline_version`, `model_id`, `annotation_source='llm_draft'`.
4. Если `confidence < meeting_analysis_states.review_threshold`, выставляется `needs_human_review = true`.
5. Для каждого созданного mention пишется `entity_mention_events.event_type='created_by_model'`.
6. После импорта `meeting_analysis_states.ner_status` становится `review`, если есть pending mentions, иначе `done`.
7. При ошибке импорта статус становится `error`, а `error_code`, `error_message`, `metadata` сохраняют диагностическую информацию для UI.

## Идентификация спикера как участника проекта

Предлагаемый web-flow:

1. После импорта встречи система показывает локальных спикеров `Speaker_1`, `Speaker_2` и аудио-примеры из `speaker_audio_samples`.
2. Пользователь выбирает, кто это: существующий участник проекта из `project_memberships`, новый участник проекта или неизвестный внешний спикер.
3. Если выбран существующий участник проекта, заполняется `meeting_speakers.project_membership_id`. `meeting_speakers.speaker_id` должен совпадать с `project_memberships.speaker_id`; если у membership еще нет голосового профиля, он создается или привязывается на этом шаге.
4. Если это новый участник проекта, создаются `users` при необходимости, `speakers` и `project_memberships`, после чего `meeting_speakers` связывается с membership и speaker без конфликта `user_id`.
5. Если это внешний спикер без аккаунта, создается `speakers` с `user_id = null`, `is_internal = false`, а `project_membership_id` можно оставить пустым или создать external membership, если этот человек важен для проектной аналитики.

Для аналитики это дает несколько уровней группировки:

- по локальным diarization labels: `meeting_speakers.local_label`;
- по глобальным людям/голосам: `speakers`;
- по пользователям приложения: `users`;
- по проектным ролям: `project_memberships.role_id` (через `project_member_roles`);
- по внутренним/внешним участникам: `is_internal`.

## Индексы

Базовые индексы:

- `users(email)`
- `users(is_internal)`
- `user_social_accounts(user_id)`
- `user_social_accounts(provider, external_id)`
- `user_role_assignments(user_id, project_id)`
- `user_role_assignments(user_id, role_id) where project_id is null`
- `user_role_assignments(user_id, role_id, project_id) where project_id is not null`
- `project_member_roles(code)`
- `project_memberships(project_id, user_id)`
- `project_memberships(project_id, speaker_id)`
- `project_memberships(project_id, role_id)`
- `project_memberships(speaker_id)`
- `project_memberships(project_id, is_internal)`
- `meetings(project_id, meeting_date)`
- `meeting_speakers(meeting_id, local_label)`
- `meeting_speakers(speaker_id)`
- `meeting_speakers(project_membership_id)`
- `transcript_segments(meeting_id, start_s)`
- `transcript_segments(meeting_speaker_id, start_s)`
- `speaker_turns(meeting_id, start_s)`
- `meeting_analysis_states(meeting_id)`
- `meeting_analysis_states(ner_status, last_processed_at)`
- `entity_mentions(entity_id)`
- `entity_mentions(meeting_id, meeting_speaker_id)`
- `entity_mentions(meeting_id, needs_human_review)`
- `entity_mentions(meeting_id, category)`
- `entity_mentions(adjudication_status)`
- `entity_mention_events(mention_id, created_at)`
- `entity_mention_events(actor_user_id, created_at)`
- `entity_summaries(entity_id)`
- `contradiction_candidates(entity_id, status)`
- `external_task_trackers(project_id)`
- `external_tasks(tracker_id, external_id)`
- `task_links(external_task_id)`
- `task_links(linked_entity_id, linked_entity_type)`

Для `pgvector`:

```sql
CREATE INDEX entity_summaries_embedding_hnsw_idx
ON entity_summaries
USING hnsw (embedding vector_cosine_ops);
```

## Что показывать в web-app

Минимальный пользовательский сценарий:

1. Пользователь входит в web-app через Django auth и получает права через `app_roles`/`user_role_assignments`.
2. Открывает проект, где видит менеджера проекта и состав команды из `project_memberships`.
3. Открывает встречу и видит diarized transcript, построенный из `speaker_turns`.
4. При необходимости раскрывает turn до исходных `transcript_segments`.
5. Для каждого локального спикера слушает `speaker_audio_samples` и связывает `meeting_speaker` с участником проекта или внешним `speaker`.
6. Фильтрует transcript и аналитику по пользователю, проектной роли, отделу или признаку `is_internal`.
7. Смотрит summary встречи из `meeting_summaries`.
8. Видит NER lifecycle встречи из `meeting_analysis_states`: pending/running/review/done/error.
9. Смотрит список сущностей, найденных в встрече, из `entity_mentions`.
10. Исправляет low-confidence mention inline; каждое действие сохраняется в `entity_mention_events`.
11. После review запускает или подтверждает построение аналитики: `entity_summaries`, эмбеддинги и meeting context.
12. Если пользователь запускает аналитику до завершения review, web-app показывает предупреждение, что расчеты будут построены по неподтвержденным mentions.
13. Открывает позицию спикера по сущности из `entity_summaries` и страницу аналитики сущностей проекта.
14. Таблица `contradiction_candidates` остаётся заглушкой схемы 0.1.0. Страница проверки противоречий в это дерево не входит.
15. Если после этого mentions были изменены, связанные summaries помечаются как устаревшие и должны быть пересчитаны перед доверием к результату.

## Что можно отложить

На первом этапе достаточно реализовать:

- `users`
- `app_roles`
- `project_member_roles`
- `user_role_assignments`
- `projects`
- `project_memberships`
- `meetings`
- `diarization_runs`
- `speakers`
- `meeting_speakers`
- `transcript_segments`
- `speaker_turns`
- `speaker_turn_segments`
- `speaker_audio_samples`
- `meeting_analysis_states`
- `entity_dictionary`
- `entity_mentions`
- `entity_mention_events`

Summaries, embeddings, contradictions, external integrations and materialized counters can be added later, once transcript import, speaker identification and NER review workflows are stable. When summaries/contradictions are introduced, their generation should remain an explicit post-review step or an explicit early-run action with a warning in UI.

## Добавления 0.2.0

Поверх схемы 0.1.0 в этом дереве есть:

- общий воркер очереди PostgreSQL для `AsrRunJob`, `NerRunJob`, `EntitySummaryRunJob`, `EntityEmbeddingRunJob` и `MeetingSummaryRunJob`;
- колонки pgvector и provenance когорты на `entity_summaries` (1024 измерения, индекс HNSW включается отдельно);
- поля meeting context на `meeting_summaries`: `purpose`, `workstreams`, `decisions_or_outcomes`, термины, хеши транскрипта и контекста, эмбеддинг темы;
- `contradiction_candidates` без новых полей retrieval/verifier. Миграции развития этой таблицы и страница `/projects/contradictions/` не публикуются.

Операционные заметки: `docs/runbooks/background_job_worker.md`, `docs/runbooks/postgres_cutover_and_rollback.md`, `docs/runbooks/entity_summary_embeddings.md`, `docs/runbooks/entity_summary_generation.md`, `docs/runbooks/meeting_context_generation.md`.

