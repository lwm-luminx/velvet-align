//! Publish a complete file in one filesystem operation, even with concurrent writers.
use std::{
    io::{self, Write},
    path::Path,
};

pub fn write(path: &Path, contents: impl AsRef<[u8]>) -> io::Result<()> {
    replace(path, |file| file.write_all(contents.as_ref()))
}

fn replace(path: &Path, fill: impl FnOnce(&mut std::fs::File) -> io::Result<()>) -> io::Result<()> {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut temp = tempfile::Builder::new().prefix(".velvet-").tempfile_in(dir)?;
    fill(temp.as_file_mut())?;
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

#[test]
fn failed_write_preserves_previous_file_and_cleans_up() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("timing.json");
    write(&path, "old").unwrap();
    assert!(
        replace(&path, |file| {
            file.write_all(b"partial")?;
            Err(io::Error::other("interrupted"))
        })
        .is_err()
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "old");
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    write(&path, "new").unwrap();
    assert_eq!(std::fs::read_to_string(path).unwrap(), "new");
}
