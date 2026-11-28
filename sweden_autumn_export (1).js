// Earth Engine Code Editor script: mean autumn phenology for Sweden, 10 years (START_YEAR to END_YEAR).
// Exports a 3-band GeoTIFF: greendown (day of year), dormancy (day of year), class (1 broadleaf, 2 conifer, 3 open).
var region = ee.Geometry.Rectangle([10.9, 55.2, 24.3, 69.3]);
var sweden = ee.FeatureCollection('USDOS/LSIB_SIMPLE/2017').filter(ee.Filter.eq('country_na', 'Sweden'));
// 10-year window. Check the last year MCD12Q2 actually has in the catalogue; lower END_YEAR if the export errors.
var START_YEAR = 2014, END_YEAR = 2023;
var years = ee.List.sequence(START_YEAR, END_YEAR);

// MCD12Q2 dates are days since 1970-01-01; convert to day of year per year.
function perYear(y) {
  y = ee.Number(y);
  var start = ee.Date.fromYMD(y, 1, 1);
  var img = ee.ImageCollection('MODIS/061/MCD12Q2')
    .filterDate(start, start.advance(1, 'year')).first();
  var d0 = start.millis().divide(86400000);
  return img.select(['MidGreendown_1', 'Dormancy_1'], ['green', 'dorm'])
    .subtract(d0).toFloat();
}
var mean = ee.ImageCollection.fromImages(years.map(perYear))
  .map(function (i) {  // keep plausible autumn dates only (1 Aug to 31 Dec)
    return i.updateMask(i.gt(213).and(i.lt(366)));
  }).mean();

// Land cover: CORINE is a stand-in. Swap for NMD (download from Naturvårdsverket, upload as an asset).
var clc = ee.Image('COPERNICUS/CORINE/V20/100m/2018').select('landcover');
var cls = clc.remap(
  [311, 313, 312, 321, 322, 324, 331, 332, 333, 335],
  [1,   1,   2,   3,   3,   3,   3,   3,   3,   3], 0)
  .reduceResolution({reducer: ee.Reducer.mode(), maxPixels: 4096})
  .reproject({crs: 'EPSG:4326', crsTransform: [0.03, 0, 10.9, 0, -0.02, 69.3]})
  .rename('class').toFloat();

var out = mean.addBands(cls).clip(sweden).unmask(0); // everything outside Sweden's border stays 0
Map.addLayer(mean.select('green'), {min: 250, max: 310, palette: ['gold', 'red', 'brown']}, 'mid-greendown');
Export.image.toDrive({
  image: out, description: 'sweden_autumn', region: region,
  crs: 'EPSG:4326', crsTransform: [0.03, 0, 10.9, 0, -0.02, 69.3], maxPixels: 1e9
});
