import cdsapi

c = cdsapi.Client()


DEST_DATA_PATH = r"/home/jsgot/data-mozambique/ERA5"

years = ['2019', '2020', '2021']

# api limit is 3720 items, therefore the split into years:
for i in years:
    c.retrieve(
        'reanalysis-era5-single-levels-monthly-means',
        {
            'format': 'netcdf',
            'product_type': 'monthly_averaged_reanalysis',
            'variable': [
                '10m_u_component_of_wind', '10m_v_component_of_wind', '2m_dewpoint_temperature',
                '2m_temperature', 'convective_precipitation', 'convective_rain_rate',
                'evaporation', 'high_vegetation_cover', 'instantaneous_large_scale_surface_precipitation_fraction',
                'large_scale_precipitation', 'large_scale_precipitation_fraction', 'large_scale_rain_rate',
                'leaf_area_index_high_vegetation', 'leaf_area_index_low_vegetation', 'low_vegetation_cover',
                'mean_sea_level_pressure', 'mean_wave_direction', 'potential_evaporation',
                'precipitation_type', 'runoff', 'sea_surface_temperature', 'soil_temperature_level_1', 'soil_temperature_level_2',
                'soil_temperature_level_3', 'soil_temperature_level_4', 'soil_type',
                'sub_surface_runoff', 'surface_latent_heat_flux', 'surface_pressure',
                'surface_runoff', 'total_column_rain_water', 'total_precipitation',
                'type_of_high_vegetation', 'type_of_low_vegetation', 'volumetric_soil_water_layer_1',
                'volumetric_soil_water_layer_2', 'volumetric_soil_water_layer_3', 'volumetric_soil_water_layer_4',
            ],
            'year': i,
            'month': [
                '01', '02', '03',
                '04', '05', '06',
                '07', '08', '09',
                '10', '11', '12',
            ],
            'area': [
                90, -180, -90,
                180,
            ],
            'time': '00:00',
        },
        DEST_DATA_PATH + r"/ERA5_monthly_mean_Mozambique" + str(i) + ".nc")
