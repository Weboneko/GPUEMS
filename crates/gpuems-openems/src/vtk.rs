use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use gpuems_core::Grid3D;

use crate::error::{OpenEmsError, OpenEmsResult};

/// Export a 3D electric field snapshot `(ex, ey, ez)` to ParaView / OpenEMS VTK `.vtr` XML.
pub fn export_e_field_vtr(
    grid: &Grid3D,
    ex: &[f32],
    ey: &[f32],
    ez: &[f32],
    path: &Path,
) -> OpenEmsResult<()> {
    let nx = grid.nx();
    let ny = grid.ny();
    let nz = grid.nz();
    let expected = nx * ny * nz;
    if ex.len() != expected || ey.len() != expected || ez.len() != expected {
        return Err(OpenEmsError::InvalidFieldLength {
            expected,
            actual: ex.len(),
        });
    }

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let file = File::create(path)?;
    let mut w = BufWriter::new(file);

    writeln!(w, "<?xml version=\"1.0\"?>")?;
    writeln!(
        w,
        "<VTKFile type=\"RectilinearGrid\" version=\"0.1\" byte_order=\"LittleEndian\">"
    )?;
    writeln!(
        w,
        "  <RectilinearGrid WholeExtent=\"0 {} 0 {} 0 {}\">",
        nx - 1,
        ny - 1,
        nz - 1
    )?;
    writeln!(
        w,
        "    <Piece Extent=\"0 {} 0 {} 0 {}\">",
        nx - 1,
        ny - 1,
        nz - 1
    )?;

    writeln!(w, "      <Coordinates>")?;
    write_coord_array(&mut w, "X", &grid.x)?;
    write_coord_array(&mut w, "Y", &grid.y)?;
    write_coord_array(&mut w, "Z", &grid.z)?;
    writeln!(w, "      </Coordinates>")?;

    writeln!(w, "      <PointData Scalars=\"E_mag\" Vectors=\"E\">")?;
    writeln!(
        w,
        "        <DataArray type=\"Float32\" Name=\"E_mag\" format=\"ascii\">"
    )?;
    for idx in 0..expected {
        let m = (ex[idx] * ex[idx] + ey[idx] * ey[idx] + ez[idx] * ez[idx]).sqrt();
        write!(w, "{m:.6e} ")?;
        if (idx + 1) % 8 == 0 {
            writeln!(w)?;
        }
    }
    writeln!(w, "\n        </DataArray>")?;

    writeln!(
        w,
        "        <DataArray type=\"Float32\" Name=\"E\" NumberOfComponents=\"3\" format=\"ascii\">"
    )?;
    for idx in 0..expected {
        writeln!(w, "{:.6e} {:.6e} {:.6e}", ex[idx], ey[idx], ez[idx])?;
    }
    writeln!(w, "        </DataArray>")?;
    writeln!(w, "      </PointData>")?;

    writeln!(w, "    </Piece>")?;
    writeln!(w, "  </RectilinearGrid>")?;
    writeln!(w, "</VTKFile>")?;
    w.flush()?;
    Ok(())
}

fn write_coord_array(w: &mut BufWriter<File>, name: &str, coords: &[f64]) -> OpenEmsResult<()> {
    writeln!(
        w,
        "        <DataArray type=\"Float32\" Name=\"{name}\" format=\"ascii\">"
    )?;
    for (i, &c) in coords.iter().enumerate() {
        if i > 0 {
            write!(w, " ")?;
        }
        write!(w, "{:.6e}", c as f32)?;
    }
    writeln!(w, "\n        </DataArray>")?;
    Ok(())
}
