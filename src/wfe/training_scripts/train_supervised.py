

GROUPS = {
    0:[], # nodata
    1:[1], # deciduous_forest
    2:[2], # coniferous_forest
    3:[3], # arable and horticulture
    4:[4], # improved grassland
    5:[5,6,7], # grassland
    6:[8,11,19], # fen, bog saltmarsh
    7:[9,10], # shrub and heath
    8:[12,15,16,17,18], # rock
    9:[13,14], # water
    10:[20], # urban
    11:[21], # suburban
}

GROUPS_CMAP = {
    0:[0,0,0], # nodata
    1:[32,218,91], # deciduous_forest
    2:[45,119,69], # coniferous_forest
    3:[197,133,62], # arable and horticulture
    4:[230,229,21], # improved grassland
    5:[158,197,62], # grassland
    6:[42,192,222], # fen, bog saltmarsh
    7:[56,179,151], # shrub and heath
    8:[124,124,124], # rock
    9:[30,50,212], # water
    10:[230,20,189], # urban
    11:[230,20,111], # suburban

}

GROUPS_NAMES = {
    0:'no_data',
    1:'deciduous_forest',
    2:'coniferous_forest',
    3:'arable_horticulture',
    4:'improved_grassland',
    5:'grassland',
    6:'fen/bog/saltmarsh',
    7:'shrub/heath',
    8:'rock',
    9:'water',
    10:'urban',
    11:'suburban',
}

VIS_PARAMS = {
    'GROUPS':GROUPS,
    'CMAP':GROUPS_CMAP,
    'NAMES':GROUPS_NAMES
}