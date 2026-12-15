from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

Race = Literal["undead", "orc", "human", "night_elf", "neutral"]
ObjectCategory = Literal["building", "unit", "hero", "tech", "upgrade", "item"]


class ObjectMeta(BaseModel):
    model_config = ConfigDict(frozen=True)

    code: str
    race: Race
    category: ObjectCategory
    name: str


def _entries(
    race: Race,
    category: ObjectCategory,
    items: list[tuple[str, str]],
) -> list[ObjectMeta]:
    return [ObjectMeta(code=code, race=race, category=category, name=name) for code, name in items]


_ALL_OBJECTS: list[ObjectMeta] = [
    # --- Undead ---
    *_entries(
        "undead",
        "building",
        [
            ("unpl", "Necropolis"),
            ("uaod", "Altar of Darkness"),
            ("usep", "Crypt"),
            ("ugrv", "Graveyard"),
            ("uzig", "Ziggurat"),
            ("utom", "Tomb of Relics"),
            ("uslh", "Slaughterhouse"),
            ("utod", "Temple of the Damned"),
            ("ubon", "Boneyard"),
            ("usap", "Sacrificial Pit"),
            ("ugol", "Haunted Gold Mine"),
        ],
    ),
    *_entries(
        "undead",
        "tech",
        [
            ("unp1", "Halls of the Dead"),
            ("unp2", "Black Citadel"),
        ],
    ),
    *_entries(
        "undead",
        "hero",
        [
            ("Udea", "Death Knight"),
            ("Ulic", "Lich"),
            ("Udre", "Dreadlord"),
            ("Ucrl", "Crypt Lord"),
        ],
    ),
    *_entries(
        "undead",
        "unit",
        [
            ("uaco", "Acolyte"),
            ("ugho", "Ghoul"),
            ("ucry", "Crypt Fiend"),
            ("ugar", "Gargoyle"),
            ("uabo", "Abomination"),
            ("umtw", "Meat Wagon"),
            ("uobs", "Obsidian Statue"),
            ("ubsp", "Destroyer"),
            ("unec", "Necromancer"),
            ("uban", "Banshee"),
            ("ufro", "Frost Wyrm"),
            ("ushd", "Shade"),
        ],
    ),
    *_entries(
        "undead",
        "upgrade",
        [
            ("uzg1", "Spirit Tower"),
            ("uzg2", "Nerubian Tower"),
            ("Ruwb", "Web"),
            ("Rubu", "Burrow"),
            ("Ruac", "Cannibalize"),
            ("Rugf", "Ghoul Frenzy"),
            ("Rusp", "Destroyer Form"),
            ("Ruex", "Exhume Corpses"),
            ("Rume", "Unholy Strength"),
            ("Rura", "Creature Attack"),
            ("Ruar", "Unholy Armor"),
            ("Rucr", "Creature Carapace"),
            ("Rufb", "Freezing Breath"),
            ("Rupc", "Disease Cloud"),
            ("Rune", "Necromancer Training"),
            ("Ruba", "Banshee Training"),
            ("Rusf", "Stone Form"),
            ("Rusl", "Skeletal Longevity"),
            ("Rusm", "Skeletal Mastery"),
        ],
    ),
    *_entries(
        "undead",
        "item",
        [
            ("rnec", "Rod of Necromancy"),
            ("ocor", "Orb of Corruption"),
            ("skul", "Sacrificial Skull"),
            ("ritd", "Ritual Dagger"),
        ],
    ),
    # --- Orc ---
    *_entries(
        "orc",
        "building",
        [
            ("ogre", "Great Hall"),
            ("oalt", "Altar of Storms"),
            ("obar", "Barracks"),
            ("otrb", "Orc Burrow"),
            ("ofor", "War Mill"),
            ("ovln", "Voodoo Lounge"),
            ("obea", "Beastiary"),
            ("osld", "Spirit Lodge"),
            ("otto", "Tauren Totem"),
            ("owtw", "Watch Tower"),
        ],
    ),
    *_entries(
        "orc",
        "tech",
        [
            ("ostr", "Stronghold"),
            ("ofrt", "Fortress"),
        ],
    ),
    *_entries(
        "orc",
        "hero",
        [
            ("Obla", "Blademaster"),
            ("Ofar", "Far Seer"),
            ("Otch", "Tauren Chieftain"),
            ("Oshd", "Shadow Hunter"),
        ],
    ),
    *_entries(
        "orc",
        "unit",
        [
            ("opeo", "Peon"),
            ("ogru", "Grunt"),
            ("ohun", "Troll Headhunter"),
            ("otbk", "Troll Berserker"),
            ("ocat", "Demolisher"),
            ("orai", "Raider"),
            ("okod", "Kodo Beast"),
            ("owyv", "Wind Rider"),
            ("otbr", "Troll Batrider"),
            ("oshm", "Shaman"),
            ("odoc", "Witch Doctor"),
            ("ospw", "Spirit Walker"),
            ("otau", "Tauren"),
        ],
    ),
    *_entries(
        "orc",
        "upgrade",
        [
            ("Roen", "Ensnare"),
            ("Robk", "Berserker Upgrade"),
            ("Robs", "Berserker Strength"),
            ("Ropg", "Pillage"),
            ("Rosp", "Spiked Barricades"),
            ("Rorb", "Reinforced Defenses"),
            ("Rome", "Steel Melee Weapons"),
            ("Rora", "Steel Ranged Weapons"),
            ("Roar", "Steel Unit Armor"),
            ("Rowd", "Witch Doctor Training"),
            ("Rost", "Shaman Training"),
            ("Rowt", "Spirit Walker Training"),
            ("Rovs", "Envenomed Spears"),
            ("Rolf", "Liquid Fire"),
            ("Rotr", "Troll Regeneration"),
            ("Ropm", "Backpack"),
            ("Rows", "Pulverize"),
            ("Robf", "Burning Oil"),
        ],
    ),
    *_entries(
        "orc",
        "item",
        [
            ("hslv", "Healing Salve"),
            ("shas", "Scroll of Speed"),
            ("oli2", "Orb of Lightning"),
            ("tgrh", "Tiny Great Hall"),
        ],
    ),
    # --- Human ---
    *_entries(
        "human",
        "building",
        [
            ("htow", "Town Hall"),
            ("halt", "Altar of Kings"),
            ("hbar", "Barracks"),
            ("hhou", "Farm"),
            ("hlum", "Lumber Mill"),
            ("hbla", "Blacksmith"),
            ("hvlt", "Arcane Vault"),
            ("hars", "Arcane Sanctum"),
            ("hwtw", "Scout Tower"),
            ("harm", "Workshop"),
            ("hgra", "Gryphon Aviary"),
        ],
    ),
    *_entries(
        "human",
        "tech",
        [
            ("hkee", "Keep"),
            ("hcas", "Castle"),
        ],
    ),
    *_entries(
        "human",
        "hero",
        [
            ("Hamg", "Archmage"),
            ("Hmkg", "Mountain King"),
            ("Hpal", "Paladin"),
            ("Hblm", "Blood Mage"),
        ],
    ),
    *_entries(
        "human",
        "unit",
        [
            ("hpea", "Peasant"),
            ("hfoo", "Footman"),
            ("hrif", "Rifleman"),
            ("hkni", "Knight"),
            ("hmpr", "Priest"),
            ("hsor", "Sorceress"),
            ("hspt", "Spell Breaker"),
            ("hmtm", "Mortar Team"),
            ("hgyr", "Flying Machine"),
            ("hmtt", "Siege Engine"),
            ("hgry", "Gryphon Rider"),
            ("hdhw", "Dragonhawk Rider"),
        ],
    ),
    *_entries(
        "human",
        "upgrade",
        [
            ("hgtw", "Guard Tower"),
            ("hctw", "Cannon Tower"),
            ("hatw", "Arcane Tower"),
            ("Rhde", "Defend"),
            ("Rhri", "Long Rifles"),
            ("Rhse", "Magic Sentry"),
            ("Rhlh", "Improved Lumber Harvesting"),
            ("Rhac", "Improved Masonry"),
            ("Rhme", "Iron Forged Swords"),
            ("Rhra", "Black Gunpowder"),
            ("Rhar", "Iron Plating"),
            ("Rhla", "Studded Leather Armor"),
            ("Rhpt", "Priest Training"),
            ("Rhst", "Sorceress Training"),
            ("Rhss", "Control Magic"),
            ("Rhfc", "Flak Cannons"),
            ("Rhgb", "Flying Machine Bombs"),
            ("Rhhb", "Storm Hammers"),
            ("Rhan", "Animal War Training"),
            ("Rhfl", "Flare"),
            ("Rhfs", "Fragmentation Shards"),
            ("Rhcd", "Cloud"),
            ("Rhsb", "Sundering Blades"),
        ],
    ),
    *_entries(
        "human",
        "item",
        [
            ("sreg", "Scroll of Regeneration"),
            ("mcri", "Mechanical Critter"),
            ("tsct", "Ivory Tower"),
            ("ssan", "Staff of Sanctuary"),
            ("ofir", "Orb of Fire"),
        ],
    ),
    # --- Night Elf ---
    *_entries(
        "night_elf",
        "building",
        [
            ("etol", "Tree of Life"),
            ("eate", "Altar of Elders"),
            ("eaom", "Ancient of War"),
            ("emow", "Moon Well"),
            ("edob", "Hunter's Hall"),
            ("eden", "Ancient of Wonders"),
            ("eaoe", "Ancient of Lore"),
            ("eaow", "Ancient of Wind"),
            ("edos", "Chimaera Roost"),
            ("etrp", "Ancient Protector"),
        ],
    ),
    *_entries(
        "night_elf",
        "tech",
        [
            ("etoa", "Tree of Ages"),
            ("etoe", "Tree of Eternity"),
        ],
    ),
    *_entries(
        "night_elf",
        "hero",
        [
            ("Edem", "Demon Hunter"),
            ("Ekee", "Keeper of the Grove"),
            ("Emoo", "Priestess of the Moon"),
            ("Ewar", "Warden"),
        ],
    ),
    *_entries(
        "night_elf",
        "unit",
        [
            ("ewsp", "Wisp"),
            ("earc", "Archer"),
            ("esen", "Huntress"),
            ("ebal", "Glaive Thrower"),
            ("edry", "Dryad"),
            ("edoc", "Druid of the Claw"),
            ("emtg", "Mountain Giant"),
            ("edot", "Druid of the Talon"),
            ("efdr", "Faerie Dragon"),
            ("ehip", "Hippogryph"),
            ("echm", "Chimaera"),
        ],
    ),
    *_entries(
        "night_elf",
        "upgrade",
        [
            ("Resm", "Strength of the Moon"),
            ("Resw", "Strength of the Wild"),
            ("Rema", "Moon Armor"),
            ("Rerh", "Reinforced Hides"),
            ("Reuv", "Ultravision"),
            ("Renb", "Nature's Blessing"),
            ("Reib", "Improved Bows"),
            ("Remk", "Marksmanship"),
            ("Resc", "Sentinel"),
            ("Remg", "Upgrade Moon Glaive"),
            ("Redt", "Druid of the Talon Training"),
            ("Redc", "Druid of the Claw Training"),
            ("Resi", "Abolish Magic"),
            ("Reht", "Hippogryph Taming"),
            ("Recb", "Corrosive Breath"),
            ("Reeb", "Mark of the Claw"),
            ("Reec", "Mark of the Talon"),
            ("Rehs", "Hardened Skin"),
            ("Rers", "Resistant Skin"),
            ("Rews", "Well Spring"),
        ],
    ),
    *_entries(
        "night_elf",
        "item",
        [
            ("moon", "Moonstone"),
            ("spre", "Staff of Preservation"),
            ("stel", "Staff of Teleportation"),
            ("pams", "Anti-magic Potion"),
            ("oven", "Orb of Venom"),
        ],
    ),
    # --- Neutral Tavern Heroes & Shared Shop Items ---
    *_entries(
        "neutral",
        "hero",
        [
            ("Nngs", "Naga Sea Witch"),
            ("Nbrn", "Dark Ranger"),
            ("Npbm", "Pandaren Brewmaster"),
            ("Nbst", "Beastmaster"),
            ("Nfir", "Firelord"),
            ("Ntin", "Tinker"),
            ("Nalc", "Alchemist"),
            ("Nplh", "Pit Lord"),
            ("Npal", "Forsaken Paladin"),
        ],
    ),
    *_entries(
        "neutral",
        "item",
        [
            ("dust", "Dust of Appearance"),
            ("stwp", "Scroll of Town Portal"),
            ("shea", "Scroll of Healing"),
            ("pnvu", "Potion of Invulnerability"),
            ("pnvl", "Potion of Lesser Invulnerability"),
            ("sneg", "Staff of Negation"),
            ("ankh", "Ankh of Reincarnation"),
            ("bspd", "Boots of Speed"),
            ("pinv", "Potion of Invisibility"),
            ("pman", "Potion of Mana"),
            ("phea", "Potion of Healing"),
            ("plcl", "Lesser Clarity Potion"),
            ("pclr", "Clarity Potion"),
            ("spro", "Scroll of Protection"),
            ("cnob", "Circlet of Nobility"),
        ],
    ),
]

OBJECTS: dict[str, ObjectMeta] = {obj.code: obj for obj in _ALL_OBJECTS}


def lookup_object(code: str) -> ObjectMeta | None:
    """Look up a Classic Warcraft III 4-character object ID."""
    return OBJECTS.get(code)
