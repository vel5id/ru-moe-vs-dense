"""
Синтетические факты для измерения «памяти» модели (идея — Allen-Zhu & Li, arXiv:2404.05405).

Вымышленные люди с 4 атрибутами (город рождения, год, профессия, хобби). Каждый человек
попадает в обучающий текст ровно K раз (K из EXPOSURES), каждый раз — другая формулировка
и порядок предложений. Группа K=0 в обучение не попадает: на ней точность должна быть
на уровне угадывания (проверка самой метрики).

Проверка: для промпта «<Имя> родился в городе» модель ранжирует ВСЕ значения атрибута
по log-prob; верный ответ на первом месте → засчитано.
"""
import random

EXPOSURES = [0, 1, 3, 10, 30, 100]
PER_BUCKET = 600

CITIES = ("Казань Самара Омск Тверь Курск Пермь Томск Тула Орёл Псков Рязань Липецк Киров Чита Сочи "
          "Брянск Иркутск Калуга Кострома Смоленск Ярославль Вологда Мурманск Барнаул Пенза Саратов "
          "Ульяновск Тамбов Астрахань Новгород Архангельск Хабаровск Оренбург Белгород Воронеж Иваново "
          "Чебоксары Сургут Магадан Абакан").split()
YEARS = [str(y) for y in range(1901, 1991)]
PROFS = ("инженер врач учитель архитектор химик физик геолог пилот журналист художник композитор агроном "
         "биолог математик историк переводчик фармацевт ветеринар строитель механик юрист экономист "
         "астроном музыкант скульптор фотограф хирург библиотекарь картограф океанолог").split()
HOBBIES = ("шахматами рыбалкой плаванием фотографией астрономией садоводством альпинизмом резьбой "
           "керамикой оригами гончарством филателией нумизматикой каллиграфией вышивкой "
           "орнитологией скалолазанием фехтованием археологией").split() + ["парусным спортом"]

MALE = ("Аркадий Борис Вадим Глеб Денис Егор Захар Игнат Кирилл Леонид Матвей Назар Олег Платон Роман "
        "Савелий Тимофей Фёдор Юлиан Ярослав Арсений Богдан Всеволод Гордей Емельян Жорж Илларион Клим "
        "Лука Мирон").split()
FEMALE = ("Алёна Белла Варвара Галина Дарина Ева Жанна Злата Инна Карина Лидия Мирослава Нонна Олеся "
          "Полина Римма Серафима Таисия Ульяна Фаина Христина Юлиана Ярина Агния Василиса Глафира "
          "Ефросинья Лиана Майя Регина").split()
C1, V1 = list("бвгдзклмнпрстфхш"), list("аеиоу")


def surname_root(r):
    return "".join(r.choice(C1).upper() if i == 0 else (r.choice(V1) if i % 2 else r.choice(C1))
                   for i in range(r.choice([3, 5])))


SUFFIX = [("ов", "ова"), ("ев", "ева"), ("ин", "ина"), ("ский", "ская"), ("ович", "ович")]


def make_people(seed=1234):
    r = random.Random(seed)
    seen, people = set(), []
    n = PER_BUCKET * len(EXPOSURES)
    while len(people) < n:
        fem = r.random() < 0.5
        sm, sf = r.choice(SUFFIX)
        name = f"{r.choice(FEMALE if fem else MALE)} {surname_root(r)}{sf if fem else sm}"
        if name in seen:
            continue
        seen.add(name)
        people.append({"name": name, "fem": fem, "city": r.choice(CITIES), "year": r.choice(YEARS),
                       "prof": r.choice(PROFS), "hobby": r.choice(HOBBIES)})
    for i, p in enumerate(people):
        p["k"] = EXPOSURES[i % len(EXPOSURES)]
    return people


def g(p, m, f):
    return f if p["fem"] else m


# Шаблоны: [0] — тот, по которому идёт проверка (промпт = текст до значения).
TEMPLATES = {
    "city": [lambda p: (f"{p['name']} {g(p, 'родился', 'родилась')} в городе", f" {p['city']}."),
             lambda p: (f"{p['name']} — {g(p, 'уроженец', 'уроженка')} города", f" {p['city']}."),
             lambda p: (f"Местом рождения, которое указывает {p['name']}, стал город", f" {p['city']}.")],
    "year": [lambda p: (f"{p['name']} {g(p, 'родился', 'родилась')} в", f" {p['year']} году."),
             lambda p: (f"{p['name']} {g(p, 'появился', 'появилась')} на свет в", f" {p['year']} году."),
             lambda p: (f"Год рождения, который называет {p['name']}, —", f" {p['year']}.")],
    "prof": [lambda p: (f"{p['name']} по профессии", f" {p['prof']}."),
             lambda p: (f"{p['name']} {g(p, 'выбрал', 'выбрала')} профессию:", f" {p['prof']}."),
             lambda p: (f"Профессия, которую {g(p, 'выбрал', 'выбрала')} {p['name']}, —", f" {p['prof']}.")],
    "hobby": [lambda p: (f"{p['name']} {g(p, 'увлекался', 'увлекалась')}", f" {p['hobby']}."),
              lambda p: (f"В свободное время {p['name']} {g(p, 'занимался', 'занималась')}", f" {p['hobby']}.")],
}
VALUES = {"city": CITIES, "year": YEARS, "prof": PROFS, "hobby": HOBBIES}


def render_bio(p, r):
    attrs = list(TEMPLATES)
    r.shuffle(attrs)
    return " ".join("".join(r.choice(TEMPLATES[a])(p)) for a in attrs)


def eval_items(p):
    """[(attr, prompt, правильное значение, все кандидаты-продолжения)]"""
    out = []
    for a, ts in TEMPLATES.items():
        prompt, _ = ts[0](p)
        cands = [ts[0](dict(p, **{a: v}))[1] for v in VALUES[a]]
        out.append((a, prompt, VALUES[a].index(p[a]), cands))
    return out


if __name__ == "__main__":
    ppl = make_people()
    r = random.Random(0)
    for p in ppl[:6]:
        print(p["k"], render_bio(p, r))
    print({a: len(v) for a, v in VALUES.items()}, len(ppl))
