#!perl
# Materials Studio Forcite PerlScript template
# Computes interfacial adsorption energy between a biopolymer chain and TiO2 (101) slab

use strict;
use Getopt::Long;
use MaterialsScript qw(:all);

my $doc_name = "tio2_101_chitosan_interface.xsd";
my $doc = $Documents{$doc_name};
die "Open $doc_name inside the active Materials Studio project first.\n" unless defined $doc;

my $forcite = Modules->Forcite;
$forcite->ChangeSettings([
    CurrentForcefield => "COMPASSIII",
    ChargeAssignment  => "Forcefield assigned",
    Quality           => "Fine",
    Ensemble3D        => "NVT",
    Temperature       => 300.0,
    NumberOfSteps     => 100000,
    TimeStep          => 1.0,
    TrajectoryFrequency => 500,
]);

print "Running geometry optimization for interface slab...\n";
my $opt = $forcite->GeometryOptimization->Run($doc);
my $e_total = $opt->Structure->PotentialEnergy;

print "Running NVT molecular dynamics...\n";
my $dyn = $forcite->Dynamics->Run($opt->Structure);
print "E_total = $e_total kcal/mol\n";
print "Complete separate Energy runs for isolated slab (E_surface) and polymer (E_polymer).\n";
print "Adsorption energy: E_ads = E_total minus (E_surface + E_polymer)\n";
