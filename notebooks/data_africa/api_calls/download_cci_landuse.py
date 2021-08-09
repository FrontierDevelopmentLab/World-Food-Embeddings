import cdsapi

# land use data from climate data store
# https://cds.climate.copernicus.eu/cdsapp#!/dataset/satellite-land-cover?tab=overview

c = cdsapi.Client()


DEST_DATA_PATH = r"/home/jsgot/data-mozambique/"


years = ["2018", "2019", "2020"]


for i in years:
    c.retrieve(
        "satellite-land-cover",
        {
            "variable": "all",
            "format": "zip",
            "year": i,
            "version": "v2.1.1",
        },
        DEST_DATA_PATH + r"/satellite-land-cover-300m" + str(i) + ".zip",
    )
    # print('Download of year ' + str(i) + ' finished')
