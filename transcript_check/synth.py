"""Synthetic document generator for Transcript Check.

Every document is drawn with Pillow from invented names, schools and courses,
so nothing in it identifies a real person or a real institution.

Two kinds of output:
  * label 1 (transcript): unofficial transcripts and grade reports in several
    layouts. Some titles do not contain the word "transcript", on purpose.
  * label 0 (not a transcript): hard negatives that look like school paperwork
    and often mention grades, credits or a GPA (school letters, course
    registrations, enrolment verifications, tuition statements), and easy
    negatives (resumes, cover letters, invoices).

The same random seed always gives the same document, because each document
gets its own random generator seeded from a string (string seeds are hashed
with SHA-512 by Python, so they do not depend on PYTHONHASHSEED).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFilter, ImageFont

# A4 at 200 dpi, the same canvas size as the MERIT pages, so page size is not
# a clue that separates MERIT positives from synthetic negatives.
PAGE_W, PAGE_H = 1654, 2339

POSITIVE_KINDS = ("transcript",)
HARD_NEGATIVE_KINDS = (
    "school_letter",
    "course_registration",
    "enrolment_verification",
    "tuition_statement",
)
EASY_NEGATIVE_KINDS = ("resume", "cover_letter", "invoice")
NEGATIVE_KINDS = HARD_NEGATIVE_KINDS + EASY_NEGATIVE_KINDS
ALL_KINDS = POSITIVE_KINDS + NEGATIVE_KINDS
N_LAYOUTS = 3

# Invented institutions. None of these is meant to be a real school.
SCHOOLS = (
    "Northbridge College",
    "Ashgrove Institute of Technology",
    "Lakemont University",
    "Riverside Polytechnic",
    "Cedarfield College of Applied Arts",
    "Westholm University",
    "Pinecrest Community College",
    "Harbourview Institute",
    "Stonegate University",
    "Maplerun College",
    "Elmwood School of Business",
    "Silverbrook Technical College",
)
FIRST = (
    "Avery",
    "Jordan",
    "Priya",
    "Mateo",
    "Lina",
    "Omar",
    "Chen",
    "Sofia",
    "Kwame",
    "Hana",
    "Ravi",
    "Elena",
    "Noah",
    "Amara",
    "Diego",
    "Yuki",
    "Farah",
    "Lucas",
    "Nadia",
    "Ethan",
)
LAST = (
    "Marlow",
    "Okafor",
    "Ventura",
    "Lindqvist",
    "Haddad",
    "Takeda",
    "Moreau",
    "Kowalski",
    "Asante",
    "Delacroix",
    "Pereira",
    "Novak",
    "Ferraro",
    "Abernathy",
    "Quinlan",
    "Sato",
    "Rahimi",
    "Bellweather",
)
STREETS = ("Maple Ave", "King St", "Harbour Rd", "Elm Crescent", "Queen St", "Birch Lane")
CITIES = ("Eastvale, ON", "Brookton, ON", "Fairhaven, ON", "Millbank, ON")
DEPTS = {
    "HRM": [
        "Intro to Human Resources",
        "Compensation",
        "Labour Relations",
        "Recruitment and Selection",
        "Training and Development",
        "Employment Law",
        "Organizational Behaviour",
    ],
    "BUS": [
        "Business Statistics",
        "Financial Accounting",
        "Marketing Principles",
        "Business Communication",
        "Operations Management",
    ],
    "PSY": ["Intro to Psychology", "Social Psychology", "Research Methods"],
    "ECO": ["Microeconomics", "Macroeconomics", "Labour Economics"],
    "ENG": ["Academic Writing", "Professional Communication"],
    "MTH": ["Calculus I", "Linear Algebra", "Probability"],
}
PROGRAMS = (
    "Human Resources Management (Diploma)",
    "Bachelor of Commerce",
    "Human Resources Management (Graduate Certificate)",
    "Bachelor of Arts, Psychology",
    "Business Administration (Advanced Diploma)",
)
LETTER_GRADES = ("A+", "A", "A-", "B+", "B", "B-", "C+", "C", "D", "F")
GRADE_POINTS = {
    "A+": 4.0,
    "A": 4.0,
    "A-": 3.7,
    "B+": 3.3,
    "B": 3.0,
    "B-": 2.7,
    "C+": 2.3,
    "C": 2.0,
    "D": 1.0,
    "F": 0.0,
}

TRANSCRIPT_TITLES = (
    "Unofficial Transcript",
    "Academic Transcript",
    "Student Academic Record",
    "Statement of Grades",
    "Grade Report",
    "Academic History",
)


@dataclass(frozen=True)
class SynthDoc:
    """One generated document and the facts the manifest needs."""

    image: Image.Image
    label: int
    kind: str
    group_id: str


def label_for_kind(kind: str) -> int:
    """Return 1 for a transcript kind and 0 for every other known kind."""
    if kind in POSITIVE_KINDS:
        return 1
    if kind in NEGATIVE_KINDS:
        return 0
    raise ValueError(f"unknown document kind: {kind!r}")


def _font(size: int) -> ImageFont.FreeTypeFont:
    # The font bundled with Pillow, so the output does not depend on which
    # fonts a member's computer has installed.
    return ImageFont.load_default(size=size)


class _Page:
    """A blank page with a writing cursor that moves down as text is added."""

    def __init__(self, rng: random.Random, layout: int) -> None:
        self.rng = rng
        self.layout = layout
        self.img = Image.new("L", (PAGE_W, PAGE_H), 255)
        self.draw = ImageDraw.Draw(self.img)
        self.margin = (110, 150, 190)[layout] + rng.randint(-15, 15)
        self.body = (30, 28, 32)[layout]
        self.y = self.margin

    def text(
        self,
        s: str,
        size: int | None = None,
        x: int | None = None,
        gap: int = 12,
        center: bool = False,
    ) -> None:
        f = _font(size or self.body)
        if center:
            x = int((PAGE_W - self.draw.textlength(s, font=f)) / 2)
        self.draw.text((x if x is not None else self.margin, self.y), s, font=f, fill=0)
        self.y += (size or self.body) + gap

    def para(self, s: str, size: int | None = None, gap: int = 26) -> None:
        f = _font(size or self.body)
        width = PAGE_W - 2 * self.margin
        line = ""
        for word in s.split():
            trial = f"{line} {word}".strip()
            if self.draw.textlength(trial, font=f) > width:
                self.text(line, size, gap=10)
                line = word
            else:
                line = trial
        if line:
            self.text(line, size, gap=10)
        self.y += gap

    def rule(self, gap: int = 18) -> None:
        self.draw.line((self.margin, self.y, PAGE_W - self.margin, self.y), fill=0, width=2)
        self.y += gap

    def row(self, cells: list[str], widths: list[float], size: int | None = None) -> None:
        f = _font(size or self.body)
        x = self.margin
        usable = PAGE_W - 2 * self.margin
        for cell, w in zip(cells, widths, strict=True):
            self.draw.text((x, self.y), cell, font=f, fill=0)
            x += int(usable * w)
        self.y += (size or self.body) + 14
        if self.layout == 1:  # ruled table rows in layout 1
            self.draw.line((self.margin, self.y - 6, PAGE_W - self.margin, self.y - 6), fill=170)

    def letterhead(self, school: str) -> None:
        if self.layout == 2:
            self.text(school, 48, center=True, gap=10)
            self.text(
                f"{self.rng.randint(10, 999)} {self.rng.choice(STREETS)}, "
                f"{self.rng.choice(CITIES)}",
                24,
                center=True,
                gap=30,
            )
        else:
            # A plain square "logo" so pages are not text-only.
            s = 90
            self.draw.rectangle(
                (self.margin, self.y, self.margin + s, self.y + s), outline=0, width=4
            )
            self.draw.text((self.margin + 25, self.y + 25), school[0], font=_font(44), fill=0)
            self.draw.text((self.margin + s + 30, self.y + 10), school, font=_font(44), fill=0)
            self.y += s + 30
        self.rule(30)


def _person(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def _student_id(rng: random.Random) -> str:
    return f"{rng.randint(100, 999)}-{rng.randint(10000, 99999)}"


def _date(rng: random.Random) -> str:
    months = ("January", "March", "May", "June", "September", "October", "December")
    return f"{rng.choice(months)} {rng.randint(1, 28)}, {rng.randint(2022, 2026)}"


def _courses(rng: random.Random, n: int) -> list[tuple[str, str, str]]:
    out = []
    for _ in range(n):
        dept = rng.choice(list(DEPTS))
        title = rng.choice(DEPTS[dept])
        code = f"{dept} {rng.randint(1, 4)}{rng.randint(0, 9)}{rng.randint(0, 9)}"
        credits = rng.choice(("3.0", "3.0", "4.0", "0.5", "1.0"))
        out.append((code, title, credits))
    return out


def _terms(rng: random.Random, n: int) -> list[str]:
    """Consecutive terms, for example Fall 2021, Winter 2022, Summer 2022."""
    year = rng.randint(2019, 2023)
    seasons = ("Fall", "Winter", "Summer")
    pos = rng.randrange(3)
    out = []
    for _ in range(n):
        out.append(f"{seasons[pos]} {year}")
        pos = (pos + 1) % 3
        if pos == 1:  # Winter starts a new calendar year
            year += 1
    return out


# ---------------------------------------------------------------- positives
def _transcript(p: _Page, school: str) -> None:
    rng = p.rng
    p.letterhead(school)
    p.text(rng.choice(TRANSCRIPT_TITLES), p.body + 16, gap=24, center=p.layout == 2)
    p.text(f"Student: {_person(rng)}")
    p.text(f"Student number: {_student_id(rng)}")
    p.text(f"Program: {rng.choice(PROGRAMS)}")
    p.text(f"Date issued: {_date(rng)}", gap=26)
    percent = rng.random() < 0.35  # some schools print percentages, not letters
    widths = [0.2, 0.5, 0.14, 0.16]
    points, total_credits = [], 0.0
    for term in _terms(rng, rng.randint(2, 4)):
        if p.y > PAGE_H - 420:
            break
        p.text(term, p.body + 4, gap=10)
        p.row(["Course", "Title", "Credits", "Grade"], widths)
        for code, title, credits in _courses(rng, rng.randint(3, 6)):
            letter = rng.choice(LETTER_GRADES)
            grade = str(rng.randint(48, 98)) if percent else letter
            p.row([code, title, credits, grade], widths)
            points.append(GRADE_POINTS[letter] * float(credits))
            total_credits += float(credits)
        gpa = sum(points) / max(total_credits, 1)
        p.text(f"Term GPA: {gpa:.2f}", gap=24)
    p.rule()
    p.text(
        f"Cumulative credits: {total_credits:.1f}    Cumulative GPA: "
        f"{sum(points) / max(total_credits, 1):.2f}"
    )
    if rng.random() < 0.5:
        p.text("This document is unofficial and is provided for the student's use.", 22)


# ----------------------------------------------------------- hard negatives
def _school_letter(p: _Page, school: str) -> None:
    rng = p.rng
    p.letterhead(school)
    p.text(_date(rng), gap=40)
    p.text("To Whom It May Concern:", gap=30)
    who = _person(rng)
    gpa = f"{rng.uniform(2.3, 4.0):.2f}"
    p.para(
        f"This letter confirms that {who} (student number {_student_id(rng)}) is "
        f"registered as a full-time student in the {rng.choice(PROGRAMS)} program at "
        f"{school} for the {rng.choice(_terms(rng, 3))} term."
    )
    if rng.random() < 0.7:  # mentions grades on purpose: a hard negative
        p.para(
            f"The student is in good academic standing with a cumulative GPA of {gpa} "
            f"and is expected to complete the program in {rng.randint(2025, 2028)}."
        )
    p.para("Please contact the Office of the Registrar if you need further information.")
    p.y += 40
    p.text("Sincerely,", gap=70)
    p.text(_person(rng))
    p.text("Office of the Registrar")


def _course_registration(p: _Page, school: str) -> None:
    rng = p.rng
    p.letterhead(school)
    p.text(
        rng.choice(("Course Registration Confirmation", "Registration Summary", "Class Schedule")),
        p.body + 16,
        gap=24,
    )
    p.text(f"Student: {_person(rng)}    ID: {_student_id(rng)}")
    p.text(f"Term: {_terms(rng, 1)[0]}    Program: {rng.choice(PROGRAMS)}", gap=30)
    widths = [0.17, 0.4, 0.12, 0.13, 0.18]
    p.row(["Course", "Title", "Credits", "Section", "Status"], widths)
    total = 0.0
    for code, title, credits in _courses(rng, rng.randint(4, 7)):
        p.row(
            [
                code,
                title,
                credits,
                f"0{rng.randint(1, 9)}",
                rng.choice(("Registered", "Registered", "Waitlisted")),
            ],
            widths,
        )
        total += float(credits)
    p.rule()
    p.text(f"Total credits registered: {total:.1f}")
    p.text("Final grades will be available after the end of term.", 22)


def _enrolment_verification(p: _Page, school: str) -> None:
    rng = p.rng
    p.letterhead(school)
    p.text("Enrolment Verification", p.body + 16, gap=24)
    p.text(f"Name: {_person(rng)}    Student number: {_student_id(rng)}", gap=30)
    widths = [0.3, 0.3, 0.4]
    p.row(["Term", "Load", "Credits attempted"], widths)
    for term in _terms(rng, rng.randint(2, 5)):
        p.row(
            [term, rng.choice(("Full-time", "Part-time")), f"{rng.choice((9, 12, 15)):.1f}"], widths
        )
    p.rule()
    p.para(
        "This verification shows enrolment status only and does not list course "
        "grades. It is issued by the Office of the Registrar.",
        24,
    )


def _tuition_statement(p: _Page, school: str) -> None:
    rng = p.rng
    p.letterhead(school)
    p.text(rng.choice(("Tuition Fee Statement", "Statement of Account")), p.body + 16, gap=24)
    p.text(f"Student: {_person(rng)}    ID: {_student_id(rng)}")
    p.text(f"Term: {_terms(rng, 1)[0]}", gap=30)
    widths = [0.6, 0.4]
    p.row(["Item", "Amount (CAD)"], widths)
    total = 0.0
    for item in (
        "Tuition",
        "Student services fee",
        "Health plan",
        "Technology fee",
        "Course materials",
    ):
        amt = rng.uniform(80, 4200) if item == "Tuition" else rng.uniform(20, 400)
        total += amt
        p.row([item, f"{amt:,.2f}"], widths)
    p.rule()
    p.text(f"Balance due: {total:,.2f}")


# ----------------------------------------------------------- easy negatives
def _resume(p: _Page, school: str) -> None:
    rng = p.rng
    name = _person(rng)
    p.text(name, 56, gap=14, center=p.layout != 0)
    p.text(
        f"{rng.randint(10, 999)} {rng.choice(STREETS)}, {rng.choice(CITIES)}",
        24,
        center=p.layout != 0,
        gap=30,
    )
    p.rule()
    p.text("Experience", p.body + 8)
    for _ in range(rng.randint(2, 3)):
        p.text(
            f"{rng.choice(('HR Assistant', 'Recruiter', 'Payroll Clerk', 'Coordinator'))}"
            f", {rng.choice(('Brightline Ltd.', 'Corvid Logistics', 'Tallis Foods'))}"
        )
        p.para(
            "- Supported hiring, onboarding and employee records for a team of "
            f"{rng.randint(20, 300)} staff.",
            26,
            gap=12,
        )
    p.text("Education", p.body + 8)
    p.text(f"{rng.choice(PROGRAMS)}, {school}, {rng.randint(2018, 2026)}")
    if rng.random() < 0.5:
        p.text(f"GPA {rng.uniform(3.0, 4.0):.1f}")
    p.text("Skills", p.body + 8)
    p.para("Excel, HRIS, interviewing, employment standards, written communication.")


def _cover_letter(p: _Page, school: str) -> None:
    rng = p.rng
    p.text(_person(rng), 40, gap=30)
    p.text(_date(rng), gap=40)
    p.text("Dear Hiring Manager,", gap=30)
    for _ in range(rng.randint(2, 4)):
        p.para(
            "I am writing to apply for the human resources position on your team. "
            "In my recent role I handled recruitment, scheduling and employee "
            "questions, and I would welcome the chance to bring that experience to "
            "your organization."
        )
    p.text("Sincerely,", gap=60)
    p.text(_person(rng))


def _invoice(p: _Page, school: str) -> None:
    rng = p.rng
    p.text(rng.choice(("Brightline Office Supply", "Corvid Logistics", "Tallis Foods")), 48, gap=20)
    p.text(f"Invoice #{rng.randint(10000, 99999)}    Date: {_date(rng)}", gap=30)
    widths = [0.5, 0.15, 0.15, 0.2]
    p.row(["Description", "Qty", "Price", "Total"], widths)
    total = 0.0
    for _ in range(rng.randint(3, 8)):
        q, pr = rng.randint(1, 20), rng.uniform(2, 300)
        total += q * pr
        p.row(
            [
                rng.choice(("Printer paper", "Toner", "Desk chair", "Delivery", "Labels")),
                str(q),
                f"{pr:.2f}",
                f"{q * pr:.2f}",
            ],
            widths,
        )
    p.rule()
    p.text(f"Amount due: {total:,.2f}")


_RENDERERS = {
    "transcript": _transcript,
    "school_letter": _school_letter,
    "course_registration": _course_registration,
    "enrolment_verification": _enrolment_verification,
    "tuition_statement": _tuition_statement,
    "resume": _resume,
    "cover_letter": _cover_letter,
    "invoice": _invoice,
}


def _degrade(img: Image.Image, rng: random.Random) -> Image.Image:
    """Make some pages look scanned. Applied the same way to both labels."""
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-1.5, 1.5), fillcolor=255, resample=Image.BICUBIC)
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
    return img


def make_document(kind: str, index: int, seed: int) -> SynthDoc:
    """Draw one document. The same (kind, index, seed) always gives the same page."""
    label = label_for_kind(kind)
    rng = random.Random(f"{seed}-{kind}-{index}")
    layout = rng.randrange(N_LAYOUTS)
    school_idx = rng.randrange(len(SCHOOLS))
    page = _Page(rng, layout)
    _RENDERERS[kind](page, SCHOOLS[school_idx])
    image = _degrade(page.img, rng)
    # A group is one template: the kind, its layout and the school on it.
    # Pages from one group never go into two different splits.
    group_id = f"synth-{kind}-L{layout}-S{school_idx:02d}"
    return SynthDoc(image=image, label=label, kind=kind, group_id=group_id)


def plan_kinds(n_transcripts: int, n_negatives: int, hard_share: float) -> list[str]:
    """List the kinds to draw: transcripts, then hard and easy negatives in turn."""
    if not 0.0 <= hard_share <= 1.0:
        raise ValueError("hard_share must be between 0 and 1")
    n_hard = round(n_negatives * hard_share)
    hard = [HARD_NEGATIVE_KINDS[i % len(HARD_NEGATIVE_KINDS)] for i in range(n_hard)]
    easy = [EASY_NEGATIVE_KINDS[i % len(EASY_NEGATIVE_KINDS)] for i in range(n_negatives - n_hard)]
    return ["transcript"] * n_transcripts + hard + easy
